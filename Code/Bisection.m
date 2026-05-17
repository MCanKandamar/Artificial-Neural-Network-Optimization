function x_opt = bisection_opt(fx, xa, xb, maxIter, tol)

    % Defaults
    if nargin < 4
        maxIter = 50;
    end
    if nargin < 5
        tol = 1e-10;
    end

    % symbolic variable
    syms x

    %derivative
    df = diff(fx,x);

    % Convert to Numeric Function
    df = matlabFunction(df);
    xk = 0;

    % Check for Condition f'(xa)f'(xb) < 0
    if df(xa)*df(xb) < 0

        for k = 0:maxIter

            xk = xa + (xb - xa)/2;
            
            % Termination Condition
            if abs(df(xk)) < tol || (xb - xa) < tol
                break;
            else
                if df(xk) * df(xa) > 0
                    xa = xk;
                else
                    xb = xk;
                end
            end
            fprintf("Iter %d: x = %.10f, interval = [%.10f %.10f]\n", k, xk, xa, xb);
        end
    else
        fprintf("Initial condition xa and xb must be opposite sign!\n");
    end
    x_opt = xk;
end

clear
clc
syms x
f = (x-1)^2 * (x-2) * (x-3);
x_opt = bisection_opt(f, -4, 4)


