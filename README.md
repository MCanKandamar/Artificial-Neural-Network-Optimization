# Artificial Neural Network & Optimization

This repository contains MATLAB implementations prepared for the MEE445
Introduction to Artificial Neural Networks course. It combines two related
study areas:

- numerical optimization algorithms for one-dimensional and multivariable
  unconstrained problems
- a lithium-ion battery state-of-charge (SOC) estimation workflow using an
  artificial neural network trained with the Levenberg-Marquardt algorithm

The code is intended for educational use and emphasizes transparent
implementations, iteration-level output, and alignment between MATLAB scripts
and the accompanying PDF reports.

## Project Structure

```text
.
|-- Code/
|   |-- Bisection.m
|   |-- GoldenSection.m
|   |-- Newton-Raphson.m
|   |-- Steepest_Decent.m
|   |-- Conjugate_Gradient.m
|   |-- Modified_Newton.m
|   |-- Gauss_Newton.m
|   `-- Levenberg_Marquardt.m
|-- Report/
|   |-- Bisection.pdf
|   |-- GoldenSection.pdf
|   |-- Newton-Raphson.pdf
|   |-- Steepest_Decent.pdf
|   |-- Conjugate_Gradient.pdf
|   |-- Modified_Newton.pdf
|   |-- Gauss_Newton.pdf
|   `-- Levenberg_Marquardt.pdf
|-- State of Charge Estimation of Lithium-Ion Batteries Using ANN Trained/
|   |-- batterySOC.m
|   |-- batteryData.mat
|   `-- batterySOC_ANN.pdf
`-- README.md
```

## Optimization Algorithms

The `Code` directory includes standalone MATLAB scripts for classical
optimization methods. Each script defines the objective function, runs the
algorithm from an initial condition, and prints iteration information to the
MATLAB command window.

### One-Dimensional Optimization

The one-dimensional scripts use the nonlinear test function:

```math
f(x) = (x - 1)^2 (x - 2)(x - 3)
```

The main local minimum in the interval `[0, 4]` is near:

```text
x* ~= 2.6404
```

| Script | Method | Derivatives | Purpose |
| --- | --- | --- | --- |
| `Bisection.m` | Bisection search on `f'(x) = 0` | First derivative | Brackets and refines a stationary point |
| `GoldenSection.m` | Golden-section search | None | Minimizes directly through interval reduction |
| `Newton-Raphson.m` | Newton-Raphson optimization | First and second derivatives | Uses local quadratic approximation for fast convergence |

### Multivariable Optimization

The multivariable scripts use the quadratic objective:

```math
f(x_1, x_2) = 3 + (x_1 - 1.5x_2)^2 + (x_2 - 2)^2
```

For this objective, the analytical minimizer is:

```text
x* = [3, 2]^T
f(x*) = 3
```

| Script | Method | Main idea |
| --- | --- | --- |
| `Steepest_Decent.m` | Steepest Descent | Uses the negative gradient direction with golden-section line search |
| `Conjugate_Gradient.m` | Conjugate Gradient | Builds conjugate search directions and applies line search |
| `Modified_Newton.m` | Modified Newton | Checks Hessian definiteness and adds diagonal damping when needed |
| `Gauss_Newton.m` | Gauss-Newton | Solves a least-squares formulation using `J'J` and `J'r` |
| `Levenberg_Marquardt.m` | Levenberg-Marquardt | Combines Gauss-Newton behavior with adaptive damping |

The Gauss-Newton and Levenberg-Marquardt scripts model the dynamic part of the
objective through the residual vector:

```math
r(x) =
\begin{bmatrix}
x_1 - 1.5x_2 \\
x_2 - 2
\end{bmatrix}
```

The reported scalar objective is then `r' * r + 3`.

## Battery SOC Estimation with ANN

The SOC project is located in:

```text
State of Charge Estimation of Lithium-Ion Batteries Using ANN Trained/
```

It implements a custom MATLAB training pipeline for battery SOC prediction.
The network is trained using a Levenberg-Marquardt style update with a manually
computed batch Jacobian.

### Data

The script loads `batteryData.mat`, which contains MATLAB table data used by
`batterySOC.m`. The model uses the following input features:

- `Voltage`
- `Current`
- `Temperature`
- `AverageVoltage`
- `AverageCurrent`

The prediction target is:

- `SOC`

The script evaluates the trained model on these datasets when available in the
MAT file:

- `trainData`
- `testData25deg`
- `testData0deg`
- `testData10deg`
- `testDataN10deg`

### Network Architecture

| Component | Configuration |
| --- | --- |
| Input layer | 5 features |
| Hidden layer | 16 neurons |
| Hidden activation | `tanh` |
| Output layer | 1 linear SOC output |
| Training method | Levenberg-Marquardt with adaptive damping |
| Line search | Golden-section search |

### Evaluation Metrics

`batterySOC.m` reports:

- training cost per iteration
- RMSE for each dataset
- mean absolute SOC error as a percentage
- success rate within a `0.05` SOC tolerance band
- convergence and prediction plots

## Requirements

Recommended environment:

- MATLAB R2016b or newer
- Symbolic Math Toolbox for the optimization scripts that use `syms`, `diff`,
  `gradient`, `hessian`, or `jacobian`
- A MATLAB version that supports local functions inside scripts

No external MATLAB toolbox is required for the custom ANN implementation beyond
standard matrix operations and plotting. The dataset is provided as a `.mat`
file.

## How to Run

1. Open MATLAB.
2. Set the repository root as the current folder.
3. Run an optimization script from the `Code` directory, for example:

   ```matlab
   run("Code/Levenberg_Marquardt.m")
   ```

4. Run the SOC estimation workflow from its own directory so that
   `batteryData.mat` is on the MATLAB path:

   ```matlab
   cd("State of Charge Estimation of Lithium-Ion Batteries Using ANN Trained")
   run("batterySOC.m")
   ```

The scripts print iteration details in the command window and create figures
for convergence or prediction performance where applicable.

## Reports

The `Report` directory contains PDF reports for each optimization method. The
SOC project includes its own report, `batterySOC_ANN.pdf`, in the SOC project
folder.

These reports document the mathematical background, algorithm flow, MATLAB
implementation, and observed results for the coursework submissions.

## Notes

- File names are kept close to the original coursework naming convention.
- `Steepest_Decent.m` preserves the original file name, although the standard
  spelling is "Steepest Descent".
- Several scripts include a local copy of the golden-section search routine for
  line-search purposes.
- The implementations prioritize readability and algorithmic traceability over
  production-level modularization.

## Course Information

- Course: MEE445 - Introduction to Artificial Neural Networks
- Topic: Numerical Optimization and ANN Training
- Author: Muslum Can KANDAMAR
- Purpose: Educational coursework and reproducible MATLAB demonstrations
