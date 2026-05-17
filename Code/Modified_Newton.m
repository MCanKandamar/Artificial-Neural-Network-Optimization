clear; clc;

%%
% Symbolic variables
syms x1 x2

% Objective Function: f(x1, x2) = 3 + (x1 - 1.5*x2)^2 + (x2 - 2)^2
f = 3 + (x1 - 1.5*x2)^2 + (x2 - 2)^2;

% Parameters
x0 = [-4; 4];        % Initial point (x0)
N_max = 100;         % Max iterations (N)
eps1 = 1e-6;         % Tolerance for function value (eps1)
eps2 = 1e-6;         % Tolerance for position change (eps2)
eps3 = 1e-6;         % Tolerance for gradient norm (eps3)

% Call the Modified Newton function
[optimal_x, optimal_f, iter] = modifiedNewton_opt(f, x0, N_max, eps1, eps2, eps3);

fprintf('\nRESULT:\n');
fprintf('Minimum Point Found: [%f, %f]\n', optimal_x(1), optimal_x(2));
fprintf('Minimum Value: %f\n', optimal_f);

%% MODIFIED NEWTON ALGORITHM FUNCTION
function [x_opt, f_opt, iter] = modifiedNewton_opt(fx, x0, N, eps1, eps2, eps3)
    % fx      : Symbolic function
    % x0      : Initial vector
    % N       : Maximum iteration count
    % eps1-3  : Tolerances

    % Initialization
    vars = symvar(fx); 
    vars = sort(vars);
    
    % Convert symbolic expressions to function handles for speed
    f_handle = matlabFunction(fx, 'Vars', {vars});
    
    % Compute Gradient and Hessian symbolic logic
    grad_sym = gradient(fx, vars);
    hess_sym = hessian(fx, vars);
    
    grad_f = matlabFunction(grad_sym, 'Vars', {vars});
    hess_f = matlabFunction(hess_sym, 'Vars', {vars});
    
    % Set initial values
    x_curr = x0(:);
    k = 0;
    
    fprintf('Start: x=[%s], f(x)=%.5f\n', num2str(x_curr'), f_handle(x_curr'));
    
    % Main Loop (k < N)
    while k < N
        
        % Compute Gradient and Hessian at x_k
        g_curr = grad_f(x_curr');
        H_curr = hess_f(x_curr');
        
        % Check for Positive Definiteness (Eigenvalue)
        eigenvalues = eig(H_curr);
        min_eig = min(eigenvalues);
        
        if min_eig > 0
            % Positive Definite
            pk = -inv(H_curr) * g_curr;
            fprintf('Iter %d: Hessian is PD. Standard Newton step.\n', k+1);
        else
            mu = abs(min_eig) + 0.1; 
            I = eye(length(x_curr));
            
            % Modified Direction: pk = -[H + uI]^-1 * gradient
            H_mod = H_curr + mu * I;
            pk = -inv(H_mod) * g_curr;
            
            fprintf('Iter %d: Hessian NOT PD. Added mu=%.4f. Modified step.\n', k+1, mu);
        end
        
        % Golden Section
        h = @(s) f_handle((x_curr + s * pk)');
        
        % Search for best step size (sk)
        alpha = goldenSection_opt(h, 0, 10, 1e-4);
        
        % Update Position: x(k+1) = x(k) + alpha * p(k)
        x_next = x_curr + alpha * pk;
        
        % Termination Criteria Check
        f_curr_val = f_handle(x_curr');
        f_next_val = f_handle(x_next');
        g_next = grad_f(x_next');
        
        delta_f = abs(f_next_val - f_curr_val);    % C2 Criteria
        delta_x = norm(x_next - x_curr);           % C3 Criteria
        norm_grad = norm(g_next);                  % C4 Criteria
        
        fprintf('       Result: x_new=[%s], alpha=%.4f, |Df|=%.1e\n', ...
            num2str(x_next', '%.4f '), alpha, delta_f);
        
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
        k = k + 1;
    end
    
    if k == N
        fprintf('--> STOPPED: Maximum iteration count reached.\n');
    end
    
    % Outputs
    x_opt = x_curr;
    f_opt = f_handle(x_opt');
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