from src.elasticity import calculate_elasticity
from src.optimize_price import optimize_product_price
from src.simulate import run_sample_simulation
from src.train_model import train_demand_model


def main() -> None:
    metrics = train_demand_model()
    elasticity = calculate_elasticity()
    optimization = optimize_product_price(product_id="SKU001")
    simulation = run_sample_simulation(product_id="SKU001")

    print("Training complete")
    print("Metrics:", metrics)
    print("Elasticity rows:", len(elasticity))
    print("Optimization rows:", len(optimization))
    print("Simulation rows:", len(simulation))


if __name__ == "__main__":
    main()
