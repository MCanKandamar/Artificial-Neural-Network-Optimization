function x_opt = newtonRaphson_opt(fx, x0, maxIter, tol)
% NewtonRaphson_opt - Newton–Raphson optimization (f'(x) = 0)
% 
% Usage:
%   xmin = newton_opt(fx, x0)
%   xmin = newton_opt(fx, x0, maxIter, tol)
%
% Inputs:
%   fx      - symbolic function of x
%   x0      - initial guess (numeric)
%   maxIter - (optional) maximum iterations  [default = 50]
%   tol     - (optional) tolerance on |f'(x)| [default = 1e-10]
%
% Outputs:
%   x_opt   - estimated minimum point

    %defaults
    if nargin < 3
        maxIter = 50;
    end
    if nargin < 4
        tol = 1e-10;
    end

    % symbolic variable
    syms x
    
    % derivatives
    df = diff(fx,x);
    d2f = diff(df,x);

    % Convert to numeric functions
    fx = matlabFunction(fx);
    df = matlabFunction(df);
    d2f = matlabFunction(d2f);

    % Initialize
    xk = x0;

    for k = 0:maxIter
    
        % Newton Step
        dx = - df(xk)/d2f(xk);
        xnew = xk + dx;
    
        fprintf("Iter %d: x = %.10f, f(x%d) = %.10f, |f'(x%d)| = %.3e, dx = %.10f\n", k, xk, k,  fx(xk), k, abs(df(xnew)), dx);
        
        % Terminate Condition
        if abs(df(xnew)) <= tol
            xk = xnew;
            break;
        end

        % Update
        xk = xnew;
        
    end

    % Output
    x_opt = xk;
end

clear
clc
syms x
f = (x-1)^2 * (x-2) * (x-3);
x_opt = newtonRaphson_opt(f,0.1)