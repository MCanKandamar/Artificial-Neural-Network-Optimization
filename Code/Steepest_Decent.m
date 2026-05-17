clear; clc;

%% --- MAIN SCRIPT ---

% Symbolic variables (for vector-based operation)
syms x1 x2

% Objective Function: f(x1, x2) = 3 + (x1 - 1.5*x2)^2 + (x2 - 2)^2
% Minimum point should be around x1=2, x2=1.
f = 3 + (x1 - 1.5*x2)^2 + (x2 - 2)^2;

% Parameters
x0 = [-4; 4];        % Initial point (Random)
N_max = 100;         % Max iterations
eps1 = 1e-6;         % Tolerance for function value
eps2 = 1e-6;         % Tolerance for position change
eps3 = 1e-6;         % Tolerance for gradient norm

% Call the Steepest Descent function
[optimal_x, optimal_f, iter] = steepestDescent_opt(f, x0, N_max, eps1, eps2, eps3);

fprintf('\nRESULT:\n');
fprintf('Minimum Point Found: [%f, %f]\n', optimal_x(1), optimal_x(2));
fprintf('Minimum Value: %f\n', optimal_f);


%% --- STEEPEST DESCENT FUNCTION ---
function [x_opt, f_opt, iter] = steepestDescent_opt(fx, x0, N, eps1, eps2, eps3)
    % fx      : Symbolic function
    % x0      : Initial vector
    % N_max   : Maximum iteration count
    % eps1    : Tolerance for function change
    % eps2    : Tolerance for position change
    % eps3    : Tolerance for gradient norm

    % Step 1: Initialization
    % Convert symbolic function to numeric handle
    vars = symvar(fx); 
    f = matlabFunction(fx, 'Vars', {vars});
    
    % Compute gradient vector (Symbolic derivative)
    grad_sym = gradient(fx, vars);
    grad_f = matlabFunction(grad_sym, 'Vars', {vars});
    
    % Set initial values
    x_curr = x0(:); % Convert to column vector
    k = 0;
    
    fprintf('Start: x=[%s], f(x)=%.5f\n', num2str(x_curr'), f(x_curr'));
    fprintf('--------------------------------------------------------------------------\n');

    % Main Loop (k < N)
    while k < N
        
        % Step 2: Compute Gradient, Direction, and Step Size
        
        % 1. Compute Gradient: Gradient f(xk)
        g_k = grad_f(x_curr'); 
        
        % 2. Determine Direction: pk = -Gradient f(xk)
        p_k = -g_k;
        
        % 3. Find Step Size (sk) via Single Dimensional Optimization
        % Find 's' that minimizes f(x_k + s * p_k)
        h = @(s) f((x_curr + s * p_k)');
        
        % Searching for best step size between 0 and 10 with precision 1e-4
        s_k = goldenSection_opt(h, 0, 10, 1e-4);
        
        % 4. Update Rule: x(k+1) = x(k) + sk * pk
        x_next = x_curr + s_k * p_k;
        
        % Step 3: Termination Criteria
        
        f_curr = f(x_curr');
        f_next = f(x_next');
        grad_next = grad_f(x_next');
        
        % Compute deltas
        delta_f = abs(f_next - f_curr);     % |Df|
        delta_x = norm(x_next - x_curr);    % |Dx|
        norm_grad = norm(grad_next);        % ||Grad||
        
        % Print status
        fprintf('Iter %d: x=[%s], s_k=%.4f, |Df|=%.1e, |Dx|=%.1e, ||Grad||=%.1e\n', ...
            k+1, num2str(x_next', '%.4f '), s_k, delta_f, delta_x, norm_grad);

        % Check conditions
        if delta_f < eps1
            fprintf('--> STOPPED: Change in function value is very small.\n');
            break;
        elseif delta_x < eps2
            fprintf('--> STOPPED: Change in position is very small.\n');
            break;
        elseif norm_grad < eps3
            fprintf('--> STOPPED: Gradient approaching zero / Local min.\n');
            break;
        end
        
        % Update for next iteration
        x_curr = x_next;
        k = k + 1;
    end
    
    if k == N
        fprintf('--> STOPPED: Maximum iteration count reached.\n');
    end
    
    % Assign Outputs
    x_opt = x_curr;
    f_opt = f(x_opt');
    iter = k;
end

%% --- GOLDEN SECTION ALGORITHM(GoldenSection.m) ---
function x_opt = goldenSection_opt(fx, xmin, xmax, dx_end)
    % Golden section constant tau
    tau = (3 - sqrt(5)) / 2;
    
    % Compute epsilon and iteration count
    eps_rel = dx_end / (xmax - xmin);
    N = ceil(-2.078 * log(eps_rel));
    
    % Check input type: 
    % If it is already a function handle (from the main loop), use it directly.
    % If it is symbolic, convert it.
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
        
        % Uncomment below if you want to see inner loop details
        %fprintf("   [GS] Iter %d: x1=%.4f, x2=%.4f\n", k, x1, x2);
    end
        % Final answer is midpoint of final interval
        x_opt = (xmin + xmax) / 2;
end