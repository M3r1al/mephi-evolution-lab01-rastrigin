import numpy as np
from experiment import run_series, trajectory


def rastrigin(x):
    return np.sum(x*x + 10*(1 - np.cos(2*np.pi*x)), axis=-1)


def simulate(method, rng, c):
    size, dim, bound = c["population"], c["dimension"], c["bound"]
    population = rng.uniform(-bound, bound, (size, dim))
    scores = rastrigin(population)
    best = population[scores.argmin()].copy()
    value = float(scores.min())
    trace = []
    for generation in range(c["generations"] + 1):
        trace.append(dict(generation=generation, evaluations=size*(generation+1), score=value))
        if generation == c["generations"]:
            break
        if method == "random":
            children = rng.uniform(-bound, bound, (size, dim))
        else:
            candidates = rng.integers(size, size=(2, size, c["tournament"]))
            winners = np.take_along_axis(candidates, scores[candidates].argmin(2)[..., None], 2)
            a, b = population[winners[..., 0]]
            # BLX-α независимо расширяет интервал между родителями в каждой координате.
            weight = rng.uniform(-c["blx_alpha"], 1+c["blx_alpha"], (size, dim))
            crossed = a + weight*(b-a)
            children = np.where(rng.random((size, 1)) < c["crossover"], crossed, a)
            mutated = rng.random((size, dim)) < c["mutation"]
            children += mutated * rng.normal(0, c["sigma"][method], (size, dim))
            children = np.clip(children, -bound, bound)
        scores = rastrigin(children)
        if scores.min() < value:
            best = children[scores.argmin()].copy()
            value = float(scores.min())
        if method != "random":
            # Перенос чемпиона без повторного вызова целевой функции.
            worst = scores.argmax()
            children[worst], scores[worst] = best, value
        population = children
    return dict(score=value, evaluations=trace[-1]["evaluations"]), trace, dict(x=best.tolist())


def figures(out, rows, history, specimens, cfg):
    trajectory(out, history, cfg, "Лучшее найденное значение f(x)")


if __name__ == "__main__":
    run_series(simulate, figures)
