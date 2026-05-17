function x_opt = goldenSection_opt(fx, xmin, xmax, dx_end)

    % Golden section constant tau
    tau = (3 - sqrt(5)) / 2;

    % Compute epsilon and iteration count
    eps_rel = dx_end / (xmax - xmin);
    N = ceil(-2.078* log(eps_rel));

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
    k=0;

    while k < N

        % Interval update
        if f2 < f1
            xmin = x1;
            x1 = x2;
            f1 = f2;
            x2 = xmax - tau * (xmax - xmin);
            f2 = f(x2);
            k = k+1;
        else
            if f1 < f2
                xmax = x2;
                x2 = x1;
                f2 = f1;
                x1 = xmin + tau * (xmax - xmin);
                f1 = f(x1);
                k = k+1;
            end
        end
        % Final answer is midpoint of final interval
        x_opt = (xmin + xmax) / 2;
        fprintf("Iter %d: x1 = %.10f, x2 = %.10f, width = %.10f\n", k, x1, x2, (xmax - xmin));
    end
end

clear
clc
syms x
f = (x-1)^2 * (x-2) * (x-3);
x_opt = goldenSection_opt(f, 0, 4, 0.0001)