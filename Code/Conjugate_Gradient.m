clear; clc;
%% MAIN SCRIPT
% Symbolic variables
syms x1 x2

% Objective Function: f(x1, x2) = 3 + (x1 - 1.5*x2)^2 + (x2 - 2)^2
f = 3 + (x1 - 1.5*x2)^2 + (x2 - 2)^2;

% Parameters
x0 = [-4; 4];        % Initial point
N_max = 100;         % Max iterations
eps1 = 1e-6;         % Tolerance for function value
eps2 = 1e-6;         % Tolerance for position change
eps3 = 1e-6;         % Tolerance for gradient norm

% Call the Conjugate Gradient function
[optimal_x, optimal_f, iter] = conjugateGradient_opt(f, x0, N_max, eps1, eps2, eps3);

fprintf('\nRESULT:\n');
fprintf('Minimum Point Found: [%f, %f]\n', optimal_x(1), optimal_x(2));
fprintf('Minimum Value: %f\n', optimal_f);

%% CONJUGATE GRADIENT FUNCTION
function [x_opt, f_opt, iter] = conjugateGradient_opt(fx, x0, N, eps1, eps2, eps3)
    % fx      : Symbolic function
    % x0      : Initial vector
    % N       : Maximum iteration count
    % eps1-3  : Tolerances

    % Initialization
    vars = symvar(fx); 
    vars = sort(vars); % Ensure consistent variable order (x1, x2)
    f = matlabFunction(fx, 'Vars', {vars});
    
    grad_sym = gradient(fx, vars);
    grad_f = matlabFunction(grad_sym, 'Vars', {vars});
    
    % Set initial values
    x_curr = x0(:);
    k = 0;
    
    % Initial Gradient and Direction (Steepest Descent for first step)
    g_curr = grad_f(x_curr');
    d_curr = -g_curr;
    
    fprintf('Start: x=[%s], f(x)=%.5f\n', num2str(x_curr'), f(x_curr'));
    
    % Main Loop (k < N)
    while k < N
        
        % Line Search (Golden Section)
        % Find 's' (alpha) that minimizes f(x_curr + s * d_curr)
        % Note: We use 'd_curr' (conjugate direction), not just gradient.
        h = @(s) f((x_curr + s * d_curr)');
        
        % Search for best step size between 0 and 10
        alpha = goldenSection_opt(h, 0, 10, 1e-4);
        
        % Update Position: x(k+1) = x(k) + alpha * d(k)
        x_next = x_curr + alpha * d_curr;
        
        % Compute New Gradient and Beta
        g_next = grad_f(x_next');
        
        % Check if gradient is effectively zero before division
        if norm(g_next) < eps3
            x_curr = x_next;
            break;
        end
        
        % Calculate Beta: ||g_next||^2 / ||g_curr||^2
        beta = (norm(g_next)^2) / (norm(g_curr)^2);
        
        % Update Direction: d(k+1) = -g(k+1) + beta * d(k)
        d_next = -g_next + beta * d_curr;
        
        % Termination Criteria
        f_curr = f(x_curr');
        f_next = f(x_next');
        
        delta_f = abs(f_next - f_curr);
        delta_x = norm(x_next - x_curr);
        norm_grad = norm(g_next);
        
        fprintf('Iter %d: x=[%s], alpha=%.4f, beta=%.4f, |Df|=%.1e\n', ...
            k+1, num2str(x_next', '%.4f '), alpha, beta, delta_f);
        
        if delta_f < eps1
            fprintf('--> STOPPED: Change in function value is very small.\n');
            break;
        elseif delta_x < eps2
            fprintf('--> STOPPED: Change in position is very small.\n');
            break;
        elseif norm_grad < eps3
            fprintf('--> STOPPED: Gradient approaching zero.\n');
            break;
        end
        
        % Update variables for next iteration
        x_curr = x_next;
        g_curr = g_next;
        d_curr = d_next;
        k = k + 1;
    end
    
    if k == N
        fprintf('--> STOPPED: Maximum iteration count reached.\n');
    end
    
    % Outputs
    x_opt = x_curr;
    f_opt = f(x_opt');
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