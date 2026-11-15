using JuMP
import Ipopt
import MathOptAI

model = Model(Ipopt.Optimizer)
@variable(model, x[1:2] >= 0)
@constraint(model, x[1] * x[2]^1.5 >= 2)
@constraint(model, x[1] + x[2] <= 5)

predictor = MathOptAI.Tanh()
y, _ = MathOptAI.add_predictor(model, MathOptAI.Tanh(), x)
@objective(model, Min, y[1] + 2*y[2])

#set_optimizer_attribute(model, "linear_solver", "spral")
optimize!(model)
println(JuMP.value.(x))
