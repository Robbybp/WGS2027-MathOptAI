using JuMP
import Ipopt
import PythonCall
import MathOptAI
torch = PythonCall.pyimport("torch")

function num_inputs(nn::PythonCall.Py)
    for layer in nn
        if Bool(PythonCall.pybuiltins.isinstance(layer, torch.nn.Linear))
            return PythonCall.pyconvert(Int, layer.in_features)
        end
    end
    error("No linear layers")
end

function num_outputs(nn::PythonCall.Py)
    x = torch.zeros(num_inputs(nn))
    y = nn(x)
    # For some reason, length works here without converting to a Julia type
    return length(y)
end

function solve_optimization(fpath)
    model = Model(Ipopt.Optimizer)
    nn = torch.load(fpath; weights_only = false)
    n_inputs = num_inputs(nn)
    @variable(model, x[1:n_inputs])
    predictor = MathOptAI.PytorchModel(fpath)
    y, _ = MathOptAI.add_predictor(model, predictor, x; gray_box = true)
    @objective(model, Min, sum(x[i]^2 for i in 1:n_inputs))
    # Note that the model's outputs correspond to digits 0-9.
    @constraint(model, y[2] >= 0.7)
    set_optimizer_attribute(model, "tol", 1e-6)
    optimize!(model)
    assert_is_solved_and_feasible(model)
    return
end

# TODO: CLI arg for custom directory?
fpath = joinpath(@__DIR__, "weights", "mnist-tanh128nodes4layers.pt")
if isfile(fpath)
    solve_optimization(fpath)
else
    println(
        """The demo NN does not exist. Please run:
        
            python MNIST/train_mnist.py

        to generate the .pt file for this network. The file should be:
        $fpath
        """
    )
end
