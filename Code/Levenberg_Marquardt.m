clear; clc;

%% MAIN SCRIPT

% Symbolic variables
syms x1 x2

% Residual Vector r(x)
% Objective f = r' * r 
% Problem: f = 3 + (x1 - 1.5*x2)^2 + (x2 - 2)^2
r = [x1 - 1.5*x2; 
     x2 - 2];

% Parameters from the flowchart
x0 = [-4; 4];        % Initial Guess
N_max = 100;         % Max Iteration
mu0 = 0.01;          % Initial Damping Factor
mu_scal = 10;        % Scaling Factor
mu_min = 1e-15;      % Min mu limit
mu_max = 1e15;       % Max mu limit

% Tolerances
eps1 = 1e-6;         % Delta f
eps2 = 1e-6;         % Delta x
eps3 = 1e-6;         % Gradient norm

% Call Levenberg-Marquardt Function
[optimal_x, optimal_f, iter] = levenbergMarquardt_opt(r, x0, N_max, mu0, mu_scal, mu_min, mu_max, eps1, eps2, eps3);

fprintf('\nRESULT:\n');
fprintf('Minimum Point Found: [%f, %f]\n', optimal_x(1), optimal_x(2));
fprintf('Minimum Value (f = r''*r + 3): %f\n', optimal_f + 3);


%% LEVENBERG-MARQUARDT ALGORITHM
function [x_opt, f_opt, iter] = levenbergMarquardt_opt(rx, x0, N, mu0, mu_scal, mu_min, mu_max, eps1, eps2, eps3)
    
    % Initialization
    vars = symvar(rx); 
    vars = sort(vars); % x1, x2 order
    
    % Function handles
    r_fun = matlabFunction(rx, 'Vars', {vars});
    J_sym = jacobian(rx, vars);
    J_fun = matlabFunction(J_sym, 'Vars', {vars});
    
    % Cost function handle (Scalar)
    f_cost = @(x_vec) sum(r_fun(x_vec').^2);
    
    x_curr = x0(:);
    mu_curr = mu0;
    k = 0;
    
    fprintf('Start: x=[%s], Cost=%.5f, mu=%.1e\n', num2str(x_curr'), f_cost(x_curr), mu_curr);
    
    % Main Loop
    while k < N
        
        % Compute f(xk), e(xk), J(xk)
        r_val = r_fun(x_curr');     % Error vector e(xk)
        J_val = J_fun(x_curr');     % Jacobian J(xk)
        f_curr = sum(r_val.^2);     % f(xk)
        
        % Gradient of objective (for termination check)
        grad_f = 2 * J_val' * r_val; 
        
        % Inner Loop for Damping Adjustment
        step_accepted = false;
        
        while ~step_accepted
            
            % Candidate Direction zk
            % zk = -[J'J + mu*I]^-1 * J'e
            JTJ = J_val' * J_val;
            JTe = J_val' * r_val;
            I = eye(length(x_curr));
            
            % Damped Hessian
            H_damped = JTJ + mu_curr * I;
            
            % Calculate Candidate Direction z_k
            z_k = -inv(H_damped) * JTe;
            
            % Check Candidate: f(xk + zk)
            x_candidate = x_curr + z_k;
            f_candidate = f_cost(x_candidate);
            
            if f_candidate < f_curr
                p_k = z_k;
                
                % Find s_k
                h_search = @(s) f_cost(x_curr + s * p_k);
                s_k = goldenSection_opt(h_search, 0, 2, 1e-4);
                
                % Update x
                x_next = x_curr + s_k * p_k;
                
                % Update mu (Decrease damping)
                mu_curr = mu_curr / mu_scal;
                
                step_accepted = true; % Exit inner loop
                
            else
                % f(xk + zk) > f(xk) -> Bad step
                
                % Update mu (Increase damping)
                mu_curr = mu_curr * mu_scal;
                
                % Check mu limits
                if (mu_curr > mu_min) && (mu_curr < mu_max)
                    % Condition satisfied: repeat inner loop with new mu
                    fprintf('   -> Rejected. Increased mu to %.1e\n', mu_curr);
                    continue; 
                else
                    % Limits exceeded: Force next iter or stop
                    fprintf('   -> Mu limit reached. Keeping current x.\n');
                    x_next = x_curr; % No movement
                    step_accepted = true; % Break inner to go to termination check
                end
            end
        end
        
        % Termination Checks
        f_next = f_cost(x_next);
        delta_f = abs(f_next - f_curr);
        delta_x = norm(x_next - x_curr);
        norm_grad = norm(grad_f); % Gradient at x_k
        
        fprintf('Iter %d: x=[%s], mu=%.1e, |Df|=%.1e, ||Grad||=%.1e\n', ...
            k+1, num2str(x_next', '%.4f '), mu_curr, delta_f, norm_grad);
        
        % Check Conditions
        if delta_f < eps1
            fprintf('--> STOPPED: Small function change\n');
            break;
        elseif delta_x < eps2
            fprintf('--> STOPPED: Small position change\n');
            break;
        elseif norm_grad < eps3
            fprintf('--> STOPPED: Gradient near zero\n');
            break;
        elseif (mu_curr < mu_min) || (mu_curr > mu_max)
            fprintf('--> STOPPED: Mu out of bounds\n');
            break;
        end
        
        % Update for next iteration
        x_curr = x_next;
        k = k + 1;
    end
    
    if k == N
        fprintf('--> STOPPED: Max iterations\n');
    end
    
    x_opt = x_curr;
    f_opt = f_cost(x_opt);
    iter = k;
end

%% GOLDEN SECTION ALGORITHM

function x_opt = goldenSection_opt(fx, xmin, xmax, dx_end)
    % Golden section constant tau
    tau = (3 - sqrt(5)) / 2;
    
    % Compute epsilon and iteration count
    eps_rel = dx_end / (xmax - xmin);
    N = ceil(-2.078 * log(eps_rel));
    
    % Check input type
    if isa(fx, 'function_handle')
        f = fx;
    else
        f = matlabFunction(fx);
    end
    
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
    x_opt = (xmin + xmax) / 2;
end