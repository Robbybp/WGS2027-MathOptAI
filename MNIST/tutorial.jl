# Copyright (c) 2024: Oscar Dowson and contributors                         #src
# Copyright (c) 2024: Triad National Security, LLC                          #src
#                                                                           #src
# Use of this source code is governed by a BSD-style license that can be    #src
# found in the LICENSE.md file.                                             #src

# # A Winter School Tutorial

# ## Setup

using JuMP
import Flux
import Ipopt
import MathOptAI
import MLDatasets
import Plots
import Printf

DATA_TRAIN = MLDatasets.MNIST(; split = :train)
DATA_TEST = MLDatasets.MNIST(; split = :test)

function data_loader(data; batchsize, shuffle = false)
    x = reshape(data.features, 28^2, :)
    y = Flux.onehotbatch(data.targets, 0:9)
    return Flux.DataLoader((x, y); batchsize, shuffle)
end

function score_model(predictor, data)
    x, y = only(data_loader(data; batchsize = length(data)))
    y_hat = predictor(x)
    is_correct = Flux.onecold(y) .== Flux.onecold(y_hat)
    return round(100 * sum(is_correct) / length(is_correct); digits = 2)
end

function plot_image(x::Matrix; kwargs...)
    return Plots.heatmap(
        x'[size(x, 1):-1:1, :];
        xlims = (1, size(x, 2)),
        ylims = (1, size(x, 1)),
        aspect_ratio = true,
        legend = false,
        xaxis = false,
        yaxis = false,
        kwargs...,
    )
end

function plot_adversarial_image(predictor, data, example)
    target = data.targets + 1
    original_y = round.(Int, 100 .* predictor(vec(data.features)))
    example_y = round.(Int, 100 .* predictor(Float32.(vec(example))))
    example_score, example_index = findmax(example_y)
    Plots.plot(
        plot_image(
            data.features;
            title = """
            Original
            Target: $(target - 1) ($(original_y[target])%)
            """,
        ),
        plot_image(
            example;
            title = """
            Adversarial
            Target: $(target - 1) ($(example_y[target])%)
            Predicted: $(example_index - 1) ($(example_score)%)
            """,
        )
    )
end

# ## Step 1: define a predictor

## ============ CHANGE BETWEEN HERE ... ========================================
predictor = Flux.Chain(
    Flux.Dense(28^2 => 32, Flux.sigmoid),
    Flux.Dense(32 => 10),
    Flux.softmax,
)
## ============ ... AND HERE ===================================================

# ## Step 2: train it

## You may change any part of this function, so long as you leave the logging.
function train_predictor!(predictor)
    println("Epoch  Loss        Train [%]   Test [%]    Time [s]")
    time_start_train = time()
    test_accuracy, time_train = 0.0, 0.0
    ## ============ CHANGE BETWEEN HERE ... ====================================
    train_loader = data_loader(DATA_TRAIN; batchsize = 256, shuffle = true)
    optimizer_state = Flux.setup(Flux.Adam(3e-4), predictor)
    for epoch in 1:30
        loss = 0.0
        for (x, y) in train_loader
            loss_batch, gradient = Flux.withgradient(predictor) do model
                return Flux.crossentropy(model(x), y)
            end
            Flux.update!(optimizer_state, predictor, only(gradient))
            loss += loss_batch
        end
    ## ============ ... AND HERE ===============================================
        loss = loss / length(train_loader)
        train_accuracy = score_model(predictor, DATA_TRAIN)
        test_accuracy = score_model(predictor, DATA_TEST)
        time_train = time() - time_start_train
        Printf.@printf(
            "  %3d  %.4e  %.4e  %.4e  %.4e\n",
            epoch, loss, train_accuracy, test_accuracy, time_train,
        )
    end
    println("FINAL TEST ACCURACY: ", test_accuracy, " [%]")
    println("TRAINING TIME: ", round(time_train; digits = 2), " [s]")
end
train_predictor!(predictor)

# ## Step 3: find adversarial images

## ============ CHANGE BETWEEN HERE ... ========================================
config = Dict{Symbol,Any}(:ReLU => MathOptAI.ReLU)
## ============ ... AND HERE ===================================================

function find_adversarial_image(test_case::NamedTuple; config)
    ## ============ CHANGE BETWEEN HERE ... ====================================
    model = Model(Ipopt.Optimizer)
    ## ============ ... AND HERE ===============================================
    set_silent(model)
    @variable(model, 0 <= x[1:28, 1:28] <= 1)
    @constraint(model, -0.05 .<= x .- test_case.features .<= 0.05)
    y, _ = MathOptAI.add_predictor(model, predictor, vec(x); config)
    @objective(model, Min, y[test_case.targets+1])
    optimize!(model)
    @assert is_solved_and_feasible(model)
    return model, value.(x)
end

begin
    model, _ = find_adversarial_image(DATA_TEST[1]; config)
    num_vars = num_variables(model)
    num_con = num_constraints(model; count_variable_in_set_constraints = false)
    println("MODEL SIZE: ", (num_vars, num_con))
end

begin
    println("Sample  Time [s]")
    time_start_optimize = time()
    examples = Matrix{Float64}[]
    for i in 1:20
        push!(examples, find_adversarial_image(DATA_TEST[i]; config) |> last)
        Printf.@printf("%6d  %.4e\n", i, time() - time_start_optimize)
    end
    time_optimize = time() - time_start_optimize
    println("OPTIMIZE TIME:", round(time_optimize; digits = 2), " [s]")
end

# ## Examples

plot_adversarial_image(predictor, DATA_TEST[1], examples[1])

#-

plot_adversarial_image(predictor, DATA_TEST[3], examples[3])

#-

plot_adversarial_image(predictor, DATA_TEST[3], examples[3])
