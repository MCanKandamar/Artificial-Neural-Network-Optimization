clear; close all; clc;
%% 
fprintf("Train data uploding..\n");
load('batteryData.mat');
X = trainData{:,{'Voltage','Current','Temperature','AverageVoltage','AverageCurrent'}};
Y = trainData.SOC;
X = X.';
Y = Y.';
fprintf("Train data uploaded.\n");
fprintf("***********************************************\n");
   
%% NETWORK PARAMETERS (Layer Sizes Structure)

dims.n_in = 5;        % Number of Input layer
dims.n_hid = 16;      % Number of Hidden layer
dims.n_out = 1;       % Number of Output layer

% Levenberg-Marquardt parameters
u_scale = 10;         % Mu scaling factor
u_min = 1e-8;         % Minimum Mu
u_max = 1e8;          % Maximum Mu
maxite = 100;         % Maximum iterations
minTraErr = 1e-3;     % Minimum error to stop training
normg = 1e-6;         % Minimum step size to stop

% Input -> Hidden
W1 = randn(dims.n_hid, dims.n_in) * 0.01; 
b1 = zeros(dims.n_hid, 1);

% Hidden -> Output
W2 = randn(dims.n_out, dims.n_hid) * 0.01;
b2 = zeros(dims.n_out, 1);


%%
x0 = [W1(:); b1(:); W2(:); b2(:)];          %initial error
[e_xk, f_xk] = ann_cost(x0, X, Y, dims);
loop1 = 1;
uk = 1;
k = 0;
f_initial = f_xk;
loss_history = [];

fprintf("Learning Starting..\n");
fprintf("Initial error: %.4f\n", f_xk);
fprintf("Number of parameters: %d\n", length(x0));
fprintf("***********************************************\n");

while loop1
    k = k+1;
    xk = x0;
    s_k = 0;
    f_next = f_xk;
    x_next = xk;

    % current error and Jacobian
    [e_xk, f_xk] = ann_cost(xk, X, Y, dims);
    j_xk = nn_jacobian_batch(xk, X, Y, dims);

    loop2 = 1;
    while loop2

        % Compute Levenberg-Marquardt step
        pk = - ((j_xk.' * j_xk) + uk*eye(size(j_xk,2))) \ (j_xk.' * e_xk);
        zk = xk + pk;

        [W1, b1, W2, b2] = unpack_weights(zk, dims);
        [e_zk, f_zk] = ann_cost(zk, X, Y, dims);

        if f_zk < f_xk

            % Line search
            h = @(s) f(xk + s*pk, X, Y, dims);
            s_k = goldenSection_opt(h, 0, 1, 0.01);

            x_next = xk + s_k*pk;  % Update

            [W1, b1, W2, b2] = unpack_weights(x_next, dims);
            [e_next, f_next] = ann_cost(x_next, X, Y, dims);

            uk = uk / u_scale;  % Reduce mu
            loop2 = 0;
        else
            uk = uk * u_scale;  % Increase Mu
        end

        if uk < u_min || uk > u_max
            loop1 = 0;
            loop2 = 0;
        end
    end

    % Terminate criteria
    if f_next < minTraErr || norm(s_k * pk) < normg || k > maxite
        loop1 = 0;
    end

    x0 = x_next;
    f_xk = f_next;
    loss_history = [loss_history, f_next];
    fprintf("Iter %d | Cost: %.5f | mu: %.5f\n", k, f_next, uk);

end

fprintf("***********************************************\n");
fprintf("Training finished. Last Cost: %.5f\n", f_xk);

figure('Name', 'Training Convergence', 'NumberTitle', 'off', 'Color', 'w');
% Logaritmik eksen (semilogy) hatanın düşüşünü daha net gösterir
semilogy(loss_history, 'b.-', 'LineWidth', 1, 'MarkerSize', 8); 
grid on;
xlabel('Iteration (k)');
ylabel('Cost Function f(x) (Log Scale)');
title(['Levenberg-Marquardt Convergence (Final Cost: ' num2str(f_xk, '%.5f') ')']);
legend('Training Loss');

%% ANALYSIS

[W1_f, b1_f, W2_f, b2_f] = unpack_weights(x0, dims);
% Define list and titles
dataset_list = {'trainData', 'testData25deg', 'testData0deg', 'testData10deg', 'testDataN10deg'};
dataset_titles = {'Training (Reference)', 'Test (25°C)', 'Test (0°C)', 'Test (10°C)', 'Test (-10°C)'};

tolerance = 0.05; 
figure('Name', 'Performance Analysis', 'NumberTitle', 'off', 'Color', 'w');
fprintf('\n=================================================================================\n');
fprintf('                DETAILED PERFORMANCE REPORT (Tolerance: ±%%%.0f)                \n', tolerance*100);
fprintf('=================================================================================\n');
fprintf('%-20s | %-10s | %-15s | %-15s\n', 'Dataset', 'RMSE', 'Mean Error (%)', 'Success Rate (%)');
fprintf('---------------------------------------------------------------------------------\n');
for i = 1:length(dataset_list)
    data_name = dataset_list{i};
    
    if evalin('base', ['exist(''', data_name, ''', ''var'')'])
        % 1. Fetch Data
        tbl = evalin('base', data_name);
        X_in = tbl{:,{'Voltage','Current','Temperature','AverageVoltage','AverageCurrent'}}';
        Y_target = tbl.SOC';
        
        % 2. Feed Forward
        Z1 = W1_f * X_in + b1_f;
        A1 = tanh(Z1); 
        Z2 = W2_f * A1 + b2_f;
        A2 = Z2; 
        
        % 3. Metric Calculation
        error = Y_target - A2;      % Difference
        abs_error = abs(error);   % Absolute Difference
        
        % RMSE
        rmse = sqrt(mean(error.^2));
        
        % Mean Error Percentage
        mean_error_percent = mean(abs_error) * 100;
        
        % --- SUCCESS RATE CALCULATION ---
        % Number of predictions within tolerance / Total number of data
        successful_count = sum(abs_error <= tolerance);
        success_rate = (successful_count / length(Y_target)) * 100;
        
        % 4. Print Result
        fprintf('%-20s | %.5f    | %% %-11.2f | %% %-11.2f\n', ...
                dataset_titles{i}, rmse, mean_error_percent, success_rate);
        
        % 5. Graph
        subplot(length(dataset_list), 1, i);
        plot(Y_target, 'r', 'LineWidth', 1); hold on;
        plot(A2, 'b:', 'LineWidth', 1.5);
        
        % Write to title to visualize error band
        if i == 1
            legend('Actual', 'Prediction', 'Location', 'east'); 
            title([dataset_titles{i} ' (Success: %' num2str(success_rate, '%.1f') ')']);
        else
            title([dataset_titles{i} ' (Success: %' num2str(success_rate, '%.1f') ')']);
        end
        
        grid on; ylabel('SOC'); ylim([0 1]);
        if i == length(dataset_list), xlabel('time'); end
    else
        fprintf('%-20s | -- NOT LOADED -- \n', dataset_titles{i});
    end
end
fprintf('=================================================================================\n');


%% Functions

function J = nn_jacobian_batch(w_vect, X, Y, dims)
    [W1, b1, W2, b2] = unpack_weights(w_vect,dims);
    m = size(X,2);
    
    % Forward Pass
    Z1 = W1*X + b1;
    A1 = tanh(Z1);
    
    n_param = numel(w_vect);
    J = zeros(dims.n_out*m, n_param);
    
    I_out = eye(dims.n_out);
    
    for i = 1:m
        xi = X(:,i);
        z1 = Z1(:,i);
        a1 = A1(:,i);
    
        % Jacobian Calculation
    
        % 1. Output layer
        d_block_W2 = kron(a1', I_out);
        d_block_b2 = I_out;
    
        % Hidden layer (tanh activation)
        d_tanh = diag(1 - a1.^2);
        dZ1_matrix = W2 * d_tanh;
    
        d_block_W1 = kron(xi', dZ1_matrix);
        d_block_b1 = dZ1_matrix;
    
        % Combine
        Ji = [d_block_W1, d_block_b1, d_block_W2, d_block_b2];
    
        row_start = (i-1)*dims.n_out + 1;
        row_end = i*dims.n_out;
        J(row_start:row_end, :) = Ji;
    end
end

function [W1, b1, W2, b2] = unpack_weights(w, dims)
    in_sz = dims.n_in; hid_sz = dims.n_hid; out_sz = dims.n_out;
    idx = 1; 
    W1 = reshape(w(idx:idx+hid_sz*in_sz-1), hid_sz, in_sz); idx=idx+hid_sz*in_sz;
    b1 = reshape(w(idx:idx+hid_sz-1), hid_sz, 1); idx=idx+hid_sz;
    W2 = reshape(w(idx:idx+out_sz*hid_sz-1), out_sz, hid_sz); idx=idx+out_sz*hid_sz;
    b2 = reshape(w(idx:idx+out_sz-1), out_sz, 1);
end

function [ex, fx]= ann_cost(w, X, Y, dims)

    [W1, b1, W2, b2] = unpack_weights(w, dims);
    Z1 = W1 * X + b1;
    A1 = tanh(Z1);           % tanh (hyperbolic tangent / tansig)
    
    % Output Layer
    Z2 = W2 * A1 + b2;
    A2 = Z2;
        
    ex = A2 - Y;             % Error Vector e(xk)
    ex = ex(:);
    fx = 0.5 * sum(ex.^2);   % Purpose function f(xk)
end


function fx = f(w, X, Y, dims)
    [~, fx] = ann_cost(w, X, Y, dims);
end


%% GOLDEN SECTION ALGORITHM
function x_opt = goldenSection_opt(f, xmin, xmax, dx_end)
    % Golden section constant tau
    tau = (3 - sqrt(5)) / 2;
    
    % Compute epsilon and iteration count
    eps_rel = dx_end / (xmax - xmin);
    N = ceil(-2.078 * log(eps_rel));
    
    
    % Initial points
    x1 = xmin + tau * (xmax - xmin);
    x2 = xmax - tau * (xmax - xmin);
    f1 = f(x1);
    f2 = f(x2);
    
    k = 0;
    while k < N
        % Interval update
        if f2 < f1
            xmin = x1;
            x1 = x2;
            f1 = f2;
            x2 = xmax - tau * (xmax - xmin);
            f2 = f(x2);
        else
            xmax = x2;
            x2 = x1;
            f2 = f1;
            x1 = xmin + tau * (xmax - xmin);
            f1 = f(x1);
        end
        k = k + 1;
    end
        % Final answer is midpoint of final interval
        x_opt = (xmin + xmax) / 2;
end

