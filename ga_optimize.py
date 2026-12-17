"""
ga_optimize.py
--------------
Genetic Algorithm (GA) that searches the hyperparameter space of
Hybrid2_LNN_KAN_NODE, instead of manual/grid tuning.

Search space (the "genes" of each individual):
  - hidden_dim      : size of the LNN/KAN-ODE hidden state
  - grid_size       : KAN spline resolution (more grid points = more
                       expressive but slower/more prone to overfit)
  - lnn_dt          : LNN Euler-integration step size (controls how fast
                       the liquid time-constant dynamics evolve)
  - solver          : ODE solver method

GA operators implemented from scratch (no external GA framework needed,
though `deap` is installed if you prefer to swap this out):
  - Selection : tournament selection
  - Crossover : uniform crossover over the gene dict
  - Mutation  : random resampling of a gene with probability p
  - Elitism   : best individual always survives to next generation
"""

import random
import copy

from hybrids import Hybrid2_LNN_KAN_NODE
from train_utils import train_model, evaluate

# ---- search space ----
SEARCH_SPACE = {
    "hidden_dim": [32, 48, 64, 96, 128],
    "grid_size": [6, 8, 10, 12, 16],
    "lnn_dt": [0.05, 0.1, 0.15, 0.2, 0.3],
    "solver": ["rk4", "euler", "midpoint"],
}


def random_individual():
    return {gene: random.choice(vals) for gene, vals in SEARCH_SPACE.items()}


def crossover(ind1, ind2):
    child = {}
    for gene in SEARCH_SPACE:
        child[gene] = ind1[gene] if random.random() < 0.5 else ind2[gene]
    return child


def mutate(ind, p=0.25):
    ind = copy.deepcopy(ind)
    for gene, vals in SEARCH_SPACE.items():
        if random.random() < p:
            ind[gene] = random.choice(vals)
    return ind


def tournament_select(pop, fitnesses, k=3):
    idxs = random.sample(range(len(pop)), k)
    best_idx = max(idxs, key=lambda i: fitnesses[i])
    return pop[best_idx]


def fitness_fn(individual, in_dim, n_classes, train_loader, val_loader,
                epochs=6, device="cpu"):
    """Trains a Hybrid2 model with the individual's hyperparameters for a
    SHORT number of epochs (GA fitness evaluation must be cheap -- full
    training only happens once for the final best individual)."""
    model = Hybrid2_LNN_KAN_NODE(
        in_dim=in_dim,
        hidden_dim=individual["hidden_dim"],
        n_classes=n_classes,
        grid_size=individual["grid_size"],
        solver=individual["solver"],
        lnn_dt=individual["lnn_dt"],
    )
    _, val_acc = train_model(model, train_loader, val_loader,
                              epochs=epochs, device=device)
    return val_acc


def run_ga(in_dim, n_classes, train_loader, val_loader,
           pop_size=8, generations=5, eval_epochs=6, device="cpu", verbose=True):
    population = [random_individual() for _ in range(pop_size)]
    best_individual, best_fitness = None, -1.0
    history = []

    for gen in range(generations):
        fitnesses = [
            fitness_fn(ind, in_dim, n_classes, train_loader, val_loader,
                       epochs=eval_epochs, device=device)
            for ind in population
        ]

        gen_best_idx = max(range(len(population)), key=lambda i: fitnesses[i])
        gen_best_fit = fitnesses[gen_best_idx]
        if gen_best_fit > best_fitness:
            best_fitness = gen_best_fit
            best_individual = copy.deepcopy(population[gen_best_idx])

        history.append(best_fitness)
        if verbose:
            print(f"  GA generation {gen+1}/{generations}: "
                  f"best_val_acc_so_far={best_fitness:.4f}  "
                  f"best_config={best_individual}")

        # elitism: keep best individual, breed the rest
        new_population = [copy.deepcopy(population[gen_best_idx])]
        while len(new_population) < pop_size:
            p1 = tournament_select(population, fitnesses)
            p2 = tournament_select(population, fitnesses)
            child = crossover(p1, p2)
            child = mutate(child)
            new_population.append(child)
        population = new_population

    return best_individual, best_fitness, history
