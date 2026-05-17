clear; clc;

%% 
% Symbolic variables
syms x1 x2

% Least Squares
% The objective is to minimize f(x) = sum(r_i(x)^2).
% f = 3 + (x1 - 1.5*x2)^2 + (x2 - 2)^2
% residual vector r(x) such that r' * r approximates the dynamic part of f.

% Residual Vector r(x)
r = [x1 - 1.5*x2; 
     x2 - 2];

% Parameters
x0 = [-4; 4];        % Initial point
N_max = 100;         % Max iterations
eps1 = 1e-6;         % Tolerance for function value (Cost)
eps2 = 1e-6;         % Tolerance for position change
eps3 = 1e-6;         % Tolerance for gradient norm

% Call the Gauss-Newton function
[optimal_x, optimal_f, iter] = gaussNewton_opt(r, x0, N_max, eps1, eps2, eps3);

fprintf('\nRESULT:\n');
fprintf('Minimum Point Found: [%f, %f]\n', optimal_x(1), optimal_x(2));
% Calculate the scalar value: f = r'*r + 3
fprintf('Minimum Value (f = r''*r + 3): %f\n', optimal_f + 3);


%% GAUSS-NEWTON ALGORITHM FUNCTION
function [x_opt, f_opt, iter] = gaussNewton_opt(rx, x0, N, eps1, eps2, eps3)
    % rx      : Symbolic Residual Vector e(x)
    % x0      : Initial vector
    % N       : Maximum iteration count
    % eps1-3  : Tolerances
    
    % 1. Initialization
    vars = symvar(rx); 
    vars = sort(vars); % Ensure variable order (x1, x2)
    
    % Convert symbolic residual to function handle
    r_fun = matlabFunction(rx, 'Vars', {vars});
    
    % Compute Jacobian Matrix Symbolically: J(x)
    J_sym = jacobian(rx, vars);
    J_fun = matlabFunction(J_sym, 'Vars', {vars});
    
    % Define Scalar Cost Function for Line Search: f(x) = sum(r_i^2)
    f_cost = @(x_vec) sum(r_fun(x_vec').^2); 
    
    x_curr = x0(:);
    k = 0;
    
    fprintf('Start: x=[%s], Cost=%.5f\n', num2str(x_curr'), f_cost(x_curr));
    fprintf('--------------------------------------------------------------------------\n');
    
    % Main Loop
    while k < N
        
        % Evaluate Jacobian and Residuals at current step
        J_val = J_fun(x_curr');
        r_val = r_fun(x_curr');
        
        % Approximate Hessian: H ~ J' * J
        JTJ = J_val' * J_val;
        
        % Gradient of the objective: g ~ J' * r
        JTr = J_val' * r_val;
        
        % Check for singularity
        if det(JTJ) < 1e-12
             fprintf('--> WARNING: Jacobian is singular. Cannot invert.\n');
             break;
        end
        
        % Calculate Direction: p_k = -[J'J]^-1 * [J'r]
        p_k = -inv(JTJ) * JTr; 
        
        % Line Search (Golden Section)
        h = @(alpha) f_cost(x_curr + alpha * p_k);
        
        % Search for best step size between 0 and 2
        alpha = goldenSection_opt(h, 0, 2, 1e-4);
        
        % Update Position: x(k+1) = x(k) + alpha * p(k)
        x_next = x_curr + alpha * p_k;
        
        % Termination Criteria
        f_curr_val = f_cost(x_curr);
        f_next_val = f_cost(x_next);
        
        % Grad(f) = 2 * J' * r
        grad_true = 2 * J_val' * r_val;
        
        delta_f = abs(f_next_val - f_curr_val);    % Change in Cost
        delta_x = norm(x_next - x_curr);           % Change in Position
        norm_grad = norm(grad_true);               % Norm of Gradient
        
        fprintf('Iter %d: x=[%s], alpha=%.4f, |Df|=%.1e, ||Grad||=%.1e\n', ...
            k+1, num2str(x_next', '%.4f '), alpha, delta_f, norm_grad);
        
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
        
        % Update for next iteration
        x_curr = x_next;
        k = k + 1;
    end
    
    if k == N
        fprintf('--> STOPPED: Maximum iteration count reached.\n');
    end
    
    % Outputs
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