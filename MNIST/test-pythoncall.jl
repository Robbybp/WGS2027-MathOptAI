import PythonCall
println("Python version: $(PythonCall.pyimport("sys").version)")
println("Numpy version:  $(PythonCall.pyimport("numpy").__version__)")

torch = PythonCall.pyimport("torch")
println("Torch version:  $(torch.__version__)")
println("Cuda available: $(torch.cuda.is_available())")

function num_parameters(nn::PythonCall.Py)
    return sum(p.numel() for p in nn.parameters() if Bool(p.requires_grad))
end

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

if !isempty(ARGS) && isfile(ARGS[1])
    fname = ARGS[1]
    println("Loading NN from file: $(fname)")
    nn = torch.load(fname; weights_only = false)
    println(nn)
    nparam = num_parameters(nn)
    ninputs = num_inputs(nn)
    noutputs = num_outputs(nn)
    println("N. inputs:             $ninputs")
    println("N. outputs:            $noutputs")
    println("N. trained parameters: $nparam")
end
