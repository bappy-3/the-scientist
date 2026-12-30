"""Simulators checked against theory. A small language model picks one and says
what to vary; it writes no physics. Each function is self-contained, because its
source is copied into the experiment file. Results must be plain numbers."""
from __future__ import annotations

import math

import numpy as np


def epidemic(contacts=8.0, infection=0.05, recovery=0.2, waning=0.0, hubs=0.0, long_range=1.0, vaccinated=0.0):
    """Infection on a contact network of 2000 people, person by person."""
    n, runs, steps = 2000, 6, 250
    out = {"attack": 0.0, "peak": 0.0, "endemic": 0.0}
    for run in range(runs):
        rng = np.random.default_rng()
        weight = np.arange(1, n + 1) ** (-0.5 * hubs)
        weight = np.cumsum(rng.permutation(weight / weight.sum()))
        m = int(round(n * contacts / 2))
        a = np.minimum(np.searchsorted(weight, rng.random(m)), n - 1)
        far = np.minimum(np.searchsorted(weight, rng.random(m)), n - 1)
        near = (a + rng.integers(1, max(2, int(contacts)) + 1, m)) % n
        b = np.where(rng.random(m) < long_range, far, near)
        source, target = np.concatenate([a, b]), np.concatenate([b, a])
        state = np.zeros(n, int)                                    # 0 susceptible, 1 infected, 2 immune
        immune = rng.random(n) < vaccinated
        state[immune] = 3                                           # vaccinated: never infected
        state[rng.choice(np.flatnonzero(~immune), 10, replace=False)] = 1
        ever, peak, late = state == 1, 0.0, []
        for step in range(steps):
            infected = state == 1
            share = infected.mean()
            peak = max(peak, share)
            if step >= steps * 2 // 3:
                late.append(share)
            if not infected.any():
                late += [0.0] * (steps - max(step + 1, steps * 2 // 3))
                break
            hit = infected[source] & (state[target] == 0) & (rng.random(2 * m) < infection)
            lost = (state == 2) & (rng.random(n) < waning)
            state[infected & (rng.random(n) < recovery)] = 2
            state[lost] = 0
            state[target[hit]] = 1
            ever[target[hit]] = True
        out["attack"] += ever.mean() / runs
        out["peak"] += peak / runs
        out["endemic"] += float(np.mean(late)) / runs
    return out


def travelling_epidemic(transmission=0.5, recovery=0.25, travel=0.01, distance_decay=2.0, travel_cut=0.0):
    """Infection spreading between 40 towns on a ring by travellers. travel_cut
    removes that share of trips, longest first. Starts in one town of 100000."""
    towns, people, dt = 40, 1e5, 0.1
    i = np.arange(towns)
    gap = np.abs(i[:, None] - i[None, :])
    gap = np.minimum(gap, towns - gap).astype(float)
    trips = np.where(gap > 0, np.maximum(gap, 1) ** -distance_decay, 0)
    trips /= trips.sum(axis=1, keepdims=True)
    left = travel_cut
    for d in range(towns // 2, 0, -1):
        share = trips[0][gap[0] == d].sum()
        remove = min(left, share)
        trips[gap == d] *= 1 - remove / max(share, 1e-12)
        left -= remove
    S, I = np.ones(towns), np.zeros(towns)
    I[0], S[0] = 1e-3, 1 - 1e-3
    arrival = np.full(towns, np.nan)
    start, t = I.copy(), 0.0
    while t < 2000 and (I.max() > 1 / people):
        force = transmission * ((1 - travel) * I + travel * trips @ I)
        force = np.where((I < 1 / people) & (force * S * people / recovery < 1), 0, force)   # less than one case
        new = np.minimum(S * (1 - np.exp(-force * dt)), S)
        S, I = S - new, I + new - recovery * I * dt
        t += dt
        arrival[np.isnan(arrival) & (I > 1e-4)] = t
    reached = ~np.isnan(arrival)
    return {"attack": float(np.mean(1 - S)), "towns_reached": float(reached.mean()),
            "arrival_time": float(arrival[reached][1:].mean()) if reached.sum() > 1 else 2000.0,
            "seeded": float(start.sum())}


def random_walk(steps=200.0, persistence=0.0, bias=0.0, trap_density=0.0):
    """Walkers on a square lattice: how far they get and how many survive traps."""
    walkers, side = 6000, 400
    rng = np.random.default_rng()
    moves = np.array([(1, 0), (0, 1), (-1, 0), (0, -1)])
    traps = rng.random((side, side)) < trap_density
    traps[0, 0] = False
    place = np.zeros((walkers, 2), int)
    alive = np.ones(walkers, bool)
    p = np.array([0.25 + bias / 4 * 3, 0.25 - bias / 4, 0.25 - bias / 4, 0.25 - bias / 4])
    heading = rng.choice(4, walkers, p=p)
    for _ in range(int(round(steps))):
        fresh = rng.random(walkers) >= persistence
        heading = np.where(fresh, rng.choice(4, walkers, p=p), heading)
        place[alive] += moves[heading[alive]]
        alive &= ~traps[place[:, 0] % side, place[:, 1] % side]
    return {"mean_squared_distance": float((place ** 2).sum(axis=1).mean()),
            "drift": float(place[:, 0].mean()), "survival": float(alive.mean())}


def reaction_front(diffusion=1.0, growth=1.0, cooperation=0.0, wind=0.0):
    """A growing population or flame invading empty space in one dimension.
    cooperation: 0 grows alone, above 0 growth needs neighbours (Allee effect)."""
    dx = 0.5 * math.sqrt(diffusion / growth)
    dt = 0.2 * dx * dx / diffusion
    cells = 1200
    u = np.zeros(cells)
    u[:60] = 1.0
    marks, t = [], 0.0
    while True:
        lap = np.empty(cells)
        lap[1:-1] = u[2:] - 2 * u[1:-1] + u[:-2]
        lap[0], lap[-1] = u[1] - u[0], u[-2] - u[-1]
        slope = np.zeros(cells)
        if wind >= 0:
            slope[1:] = u[1:] - u[:-1]
        else:
            slope[:-1] = u[1:] - u[:-1]
        u = u + dt * (diffusion * lap / dx ** 2 - wind * slope / dx
                      + growth * u * (1 - u) * ((1 - cooperation) + cooperation * 2 * u))
        u[0] = 1.0
        t += dt
        front = int((u > 0.5).sum())
        if len(marks) == 0 and front > 500:
            marks.append((t, front * dx))
        if front > 1000 or t * growth > 900:
            marks.append((t, front * dx))
            break
    if len(marks) < 2:
        return {"speed": 0.0}
    return {"speed": (marks[1][1] - marks[0][1]) / (marks[1][0] - marks[0][0])}


def oscillators(coupling=2.0, spread=0.5, delay=0.0, linked=1.0):
    """600 oscillators with different natural speeds pulling on each other
    (Kuramoto). linked: share of oscillators that feel the others."""
    n, dt = 600, 0.05
    speed = spread * np.tan(math.pi * ((np.arange(n) + 0.5) / n - 0.5) * 0.995)
    order = np.random.default_rng(1).permutation(n)
    speed = speed[order]
    pull = np.where(np.arange(n) < linked * n, coupling, 0.0)
    phase = np.random.default_rng(2).random(n) * 2 * math.pi
    lag = int(round(delay / dt))
    past, late = [], []
    for step in range(2400):
        field = np.exp(1j * phase).mean()
        past.append(field)
        seen = past[max(0, step - lag)]
        phase = phase + dt * (speed + pull * np.imag(seen * np.exp(-1j * phase)))
        if step >= 1200:
            late.append(abs(field))
    return {"synchrony": float(np.mean(late)), "fluctuation": float(np.std(late))}


def percolation(occupancy=0.6, correlation=0.0):
    """Open sites on a 90 x 90 grid: does anything connect across?
    correlation: 0 random sites, towards 1 open sites come in patches."""
    side, runs = 90, 12
    giant = spans = 0.0
    for _ in range(runs):
        noise = np.random.default_rng().normal(size=(side, side))
        if correlation > 0:
            smooth = sum(np.roll(np.roll(noise, i, 0), j, 1) for i in (-1, 0, 1) for j in (-1, 0, 1)) / 3
            noise = math.sqrt(1 - correlation) * noise + math.sqrt(correlation) * smooth
        cells = noise <= np.quantile(noise, occupancy)
        label = np.where(cells, np.arange(1, side * side + 1).reshape(side, side), 0)
        while True:                                        # each site takes its neighbours' largest label
            new = label.copy()
            for axis in (0, 1):
                for flip in (False, True):
                    view = np.moveaxis(new, axis, 0)
                    view = view[::-1] if flip else view
                    for k in range(1, side):
                        view[k] = np.where(view[k] > 0, np.maximum(view[k], view[k - 1] * (view[k] > 0)), 0)
            if (new == label).all():
                break
            label = new
        counts = np.bincount(label.ravel())[1:]
        giant += counts.max() / (side * side) / runs if len(counts) else 0
        spans += bool(set(label[0][label[0] > 0]) & set(label[-1][label[-1] > 0])) / runs
    return {"largest_cluster": float(giant), "crossing_probability": float(spans)}


def predator_prey(prey_growth=1.0, capacity=10.0, hunting=0.5, handling=0.1, predator_death=0.5, conversion=0.5):
    """Prey with limited food and predators that need time to eat (Rosenzweig-MacArthur)."""
    x, y, dt = capacity / 2, 1.0, 0.02

    def change(x, y):
        eaten = hunting * x / (1 + hunting * handling * x) * y
        return prey_growth * x * (1 - x / capacity) - eaten, conversion * eaten - predator_death * y

    late = []
    for step in range(20000):
        a, b = change(x, y)
        c, d = change(x + dt / 2 * a, y + dt / 2 * b)
        x, y = max(x + dt * c, 0.0), max(y + dt * d, 0.0)
        if step >= 12000:
            late.append((x, y))
    late = np.array(late)
    return {"prey_mean": float(late[:, 0].mean()), "predator_mean": float(late[:, 1].mean()),
            "prey_swing": float(np.ptp(late[:, 0]))}


def waiting_line(arrival=0.7, service=1.0, servers=1.0, irregularity=1.0):
    """Customers, packets or patients queueing. irregularity: 0 perfectly regular
    service, 1 random service times."""
    count, runs, lines = 4000, 120, max(1, int(round(servers)))
    rng = np.random.default_rng()
    free = np.zeros((runs, lines))
    now, wait = np.zeros(runs), np.zeros(runs)
    rows = np.arange(runs)
    for customer in range(count):
        now += rng.exponential(1 / arrival, runs)
        k = free.argmin(axis=1)
        begin = np.maximum(now, free[rows, k])
        free[rows, k] = begin + ((1 - irregularity) + irregularity * rng.exponential(1, runs)) / service
        if customer >= count // 4:
            wait += begin - now
    return {"mean_wait": float(wait.mean() / (count - count // 4))}


def learner(samples=60.0, features=10.0, noise=0.5, learning_rate=0.1, passes=400.0, shrinkage=0.0):
    """A linear model trained by gradient descent; error on unseen data."""
    n, d, runs = int(round(samples)), int(round(features)), 400
    rng = np.random.default_rng()
    X = rng.normal(size=(runs, n, d))
    truth = rng.normal(size=(runs, d, 1))
    truth /= np.sqrt((truth ** 2).sum(axis=1, keepdims=True))          # the signal always has size 1
    y = X @ truth + noise * rng.normal(size=(runs, n, 1))
    A, b = np.swapaxes(X, 1, 2) @ X / n, np.swapaxes(X, 1, 2) @ y / n
    w = np.zeros((runs, d, 1))
    for _ in range(int(round(passes))):
        w = w - learning_rate * (A @ w - b + shrinkage * w)
        w = np.clip(w, -1e6, 1e6)
    return {"test_error": float(((w - truth) ** 2).sum(axis=1).mean() + noise ** 2),
            "excess_error": float(((w - truth) ** 2).sum(axis=1).mean())}


def behaving_epidemic(transmission=0.5, recovery=0.25, caution=0.0, memory=0.0):
    """Infection in a well-mixed population that avoids contact when it sees many
    cases. caution: how strongly people react. memory: how many days their
    picture of the outbreak lags behind it."""
    dt, t = 0.1, 0.0
    S, I = 1 - 1e-4, 1e-4
    seen, peak = I, I
    while t < 4000 and I > 1e-6:
        force = transmission / (1 + caution * seen)
        new = min(S * (1 - math.exp(-force * I * dt)), S)
        S, I = S - new, I + new - recovery * I * dt
        seen = I if memory < dt else seen + (I - seen) * dt / memory
        peak = max(peak, I)
        t += dt
    return {"attack": float(1 - S), "peak": float(peak)}


def group_contagion(pairwise=1.5, group=0.0, seeded=0.01):
    """Spreading through pairs and through groups of three in a well-mixed
    population (mean field of simplicial contagion). Time is in recovery times.
    group: infection that needs two infected members of a group."""
    share, dt = float(seeded), 0.05
    for _ in range(8000):
        share += dt * share * (-1 + (pairwise + group * share) * (1 - share))
        share = min(max(share, 0.0), 1.0)
    return {"endemic": share}


def _cautious_size(r0: float, caution: float) -> float:
    """Final size when contact falls as 1 / (1 + caution * I), with no lag. From
    solving dI/dS = -1 + (1 + caution * I) / (r0 * S) exactly; for caution > r0."""
    r, a = 1 / r0, caution / r0
    c = 1 / (1 - a) + r / a
    s = 0.5
    for _ in range(200):
        s = (1 - a) * (c * s ** a - r / a)
    return 1 - s


def _final_size(r0: float) -> float:
    s = 0.5
    for _ in range(200):
        s = 1 - math.exp(-r0 * s)
    return s


# For each simulator: what it covers, allowed ranges, outputs, and known results
# (settings, output, expected value, tolerance, where the expectation comes from).
CATALOGUE = {
    "epidemic": {
        "about": "disease, rumour, opinion or malware spreading person to person on a contact network; immunity loss; "
                 "vaccination; hubs; local or long-range contacts",
        "ranges": {"contacts": (2, 20), "infection": (0.005, 0.5), "recovery": (0.05, 1), "waning": (0, 0.2),
                   "hubs": (0, 1), "long_range": (0, 1), "vaccinated": (0, 0.9)},
        "outputs": ["attack", "peak", "endemic"],
        "known": [(dict(contacts=10, infection=0.05, recovery=0.24), "attack",
                   lambda: _final_size(10 * 0.05 / (1 - 0.95 * 0.76)), 0.05, "final-size equation on a random network"),
                  (dict(contacts=4, infection=0.02, recovery=0.5), "attack", lambda: 0.006, 0.006,
                   "below the epidemic threshold only the first cases and few others are infected"),
                  (dict(contacts=20, infection=0.02, recovery=0.1, waning=0.05), "endemic", lambda: 0.75 / 3, 0.04,
                   "SIRS balance (1 - 1/R0) * waning / (waning + recovery)")]},
    "travelling_epidemic": {
        "about": "disease spreading between towns or regions through human mobility; travel restrictions; distance "
                 "decay of trips; how much mobility detail matters",
        "ranges": {"transmission": (0.3, 1.5), "recovery": (0.1, 0.5), "travel": (0.0005, 0.2),
                   "distance_decay": (0.5, 4), "travel_cut": (0, 0.95)},
        "outputs": ["attack", "arrival_time", "towns_reached"],
        "known": [(dict(transmission=0.5, recovery=0.25, travel=0.1), "attack", lambda: _final_size(2), 0.02,
                   "final-size equation in every town"),
                  (dict(transmission=0.5, recovery=0.25, travel=0.0), "attack", lambda: _final_size(2) / 40, 0.002,
                   "without travel only the first town is infected")]},
    "random_walk": {
        "about": "diffusion, animal or cell movement, search and foraging, trapping",
        "ranges": {"steps": (20, 600), "persistence": (0, 0.95), "bias": (0, 0.9), "trap_density": (0, 0.1)},
        "outputs": ["mean_squared_distance", "drift", "survival"],
        "known": [(dict(steps=200), "mean_squared_distance", lambda: 200, 10, "free diffusion: distance squared = steps"),
                  (dict(steps=400, persistence=0.5), "mean_squared_distance", lambda: 400 * 3 - 4, 60,
                   "persistent walk: steps * (1 + p) / (1 - p)"),
                  (dict(steps=200, bias=0.4), "drift", lambda: 80, 2, "drift = bias * steps")]},
    "reaction_front": {
        "about": "invasion of a species, flame, tumour or chemical wave into empty space; diffusion with growth",
        "ranges": {"diffusion": (0.1, 10), "growth": (0.1, 5), "cooperation": (0, 1), "wind": (-0.2, 1)},
        "outputs": ["speed"],
        "known": [(dict(diffusion=1, growth=1), "speed", lambda: 2.0, 0.1, "Fisher wave speed 2 * sqrt(D * r)"),
                  (dict(diffusion=4, growth=0.5), "speed", lambda: 2 * math.sqrt(2), 0.15, "Fisher wave speed"),
                  (dict(diffusion=1, growth=1, cooperation=1), "speed", lambda: 1.0, 0.06,
                   "u^2 (1 - u) front with rate 2: speed sqrt(D * 2 / 2)")]},
    "oscillators": {
        "about": "synchronisation of clocks, neurons, power grids, fireflies; delayed coupling",
        "ranges": {"coupling": (0, 8), "spread": (0.1, 2), "delay": (0, 2), "linked": (0.1, 1)},
        "outputs": ["synchrony", "fluctuation"],
        "known": [(dict(coupling=2, spread=0.5), "synchrony", lambda: math.sqrt(1 - 1 / 2), 0.04,
                   "Kuramoto: sqrt(1 - 2 * spread / coupling)"),
                  (dict(coupling=0.3, spread=0.5), "synchrony", lambda: 0.05, 0.06, "no synchrony below the threshold")]},
    "percolation": {
        "about": "connectivity of porous rock, materials, forests or networks; when a path across appears",
        "ranges": {"occupancy": (0.3, 0.9), "correlation": (0, 0.9)},
        "outputs": ["largest_cluster", "crossing_probability"],
        "known": [(dict(occupancy=0.5), "crossing_probability", lambda: 0.0, 0.1, "below the threshold 0.593 nothing crosses"),
                  (dict(occupancy=0.7), "crossing_probability", lambda: 1.0, 0.05, "above the threshold a path always crosses"),
                  (dict(occupancy=0.9), "largest_cluster", lambda: 0.9, 0.01, "far above it nearly all open sites connect")]},
    "predator_prey": {
        "about": "population cycles, ecology, harvesting, resource and consumer dynamics",
        "ranges": {"prey_growth": (0.2, 3), "capacity": (3, 40), "hunting": (0.1, 2), "handling": (0, 0.5),
                   "predator_death": (0.1, 1), "conversion": (0.2, 1)},
        "outputs": ["prey_mean", "predator_mean", "prey_swing"],
        "known": [(dict(handling=0, capacity=10), "prey_mean", lambda: 2.0, 0.05,
                   "equilibrium prey = death / (conversion * hunting)"),
                  (dict(handling=0, capacity=10), "predator_mean", lambda: 1.6, 0.05,
                   "equilibrium predators = growth * (1 - prey / capacity) / hunting")]},
    "waiting_line": {
        "about": "queues, congestion, hospital waiting, traffic of packets, service capacity",
        "ranges": {"arrival": (0.1, 0.9), "service": (1, 3), "servers": (1, 4), "irregularity": (0, 1)},
        "outputs": ["mean_wait"],
        "known": [(dict(arrival=0.7, service=1), "mean_wait", lambda: 0.7 / 0.3, 0.2, "M/M/1 queue: load / (service - arrival)"),
                  (dict(arrival=0.7, service=1, irregularity=0), "mean_wait", lambda: 0.7 / 0.6, 0.1,
                   "regular service halves the wait (Pollaczek-Khinchine)")]},
    "learner": {
        "about": "machine learning: data efficiency, overfitting, regularisation, learning rate, early stopping",
        "ranges": {"samples": (15, 300), "features": (2, 40), "noise": (0.05, 2), "learning_rate": (0.005, 0.3),
                   "passes": (5, 800), "shrinkage": (0, 1)},
        "outputs": ["excess_error", "test_error"],
        "known": [(dict(samples=60, features=10, noise=0.5, learning_rate=0.3, passes=800), "excess_error",
                   lambda: 0.25 * 10 / 49, 0.004, "least squares: noise^2 * d / (n - d - 1)"),
                  (dict(samples=100, features=10, noise=0.05, learning_rate=0.005, passes=5), "excess_error",
                   lambda: (1 - 0.005) ** 10, 0.02, "barely trained: the error is almost all still there")]},
    "behaving_epidemic": {
        "about": "feedback between an outbreak and human behaviour: distancing or caution that rises with cases, "
                 "delayed reaction",
        "ranges": {"transmission": (0.2, 1), "recovery": (0.05, 0.5), "caution": (0, 100), "memory": (0, 40)},
        "outputs": ["attack", "peak"],
        "known": [(dict(transmission=0.5, recovery=0.25), "attack", lambda: _final_size(2), 0.01,
                   "final-size equation when nobody reacts"),
                  (dict(transmission=0.5, recovery=0.25), "peak", lambda: 0.5 - math.log(2) / 2, 0.005,
                   "SIR peak 1 - (1 + ln R0) / R0"),
                  (dict(transmission=0.5, recovery=0.25, caution=50), "attack", lambda: _cautious_size(2, 50), 0.015,
                   "exact solution when caution follows the cases without delay")]},
    "group_contagion": {
        "about": "higher-order interactions: spreading of disease, opinion or behaviour through groups as well as "
                 "pairs; sudden jumps and dependence on how it started",
        "ranges": {"pairwise": (0.1, 3), "group": (0, 8), "seeded": (0.001, 0.8)},
        "outputs": ["endemic"],
        "known": [(dict(pairwise=2), "endemic", lambda: 0.5, 0.002, "pairs only: 1 - 1 / strength"),
                  (dict(pairwise=0.8, group=4, seeded=0.6), "endemic", lambda: (3.2 + math.sqrt(3.2 ** 2 - 3.2)) / 8,
                   0.002, "upper stationary state with groups (Iacopini et al. 2019)"),
                  (dict(pairwise=0.8, group=4, seeded=0.01), "endemic", lambda: 0.0, 0.002,
                   "a small seed dies out in the bistable region")]},
}
WORDS = {
    "contacts": "contacts per person", "infection": "chance of infection per contact per step",
    "recovery": "recovery rate", "waning": "rate of losing immunity", "hubs": "how uneven the number of contacts is",
    "long_range": "share of contacts that are far away", "vaccinated": "share vaccinated beforehand",
    "attack": "share ever infected", "peak": "largest share infected at once", "endemic": "share infected in the long run",
    "transmission": "transmission rate", "travel": "share of contacts made in other towns",
    "distance_decay": "how fast trips fall off with distance", "travel_cut": "share of trips removed, longest first",
    "arrival_time": "mean time until the disease reaches a town", "towns_reached": "share of towns reached",
    "steps": "steps walked", "persistence": "chance of keeping the direction", "bias": "drift towards one side",
    "trap_density": "share of sites that are traps", "mean_squared_distance": "mean squared distance travelled",
    "drift": "mean displacement", "survival": "share not trapped",
    "diffusion": "diffusion coefficient", "growth": "growth rate", "cooperation": "how much growth needs neighbours",
    "wind": "flow speed", "speed": "speed of the front",
    "coupling": "coupling strength", "spread": "spread of natural speeds", "delay": "delay of the coupling",
    "linked": "share of oscillators that feel the others", "synchrony": "synchrony, 0 to 1",
    "fluctuation": "fluctuation of the synchrony",
    "occupancy": "share of open sites", "correlation": "how patchy the open sites are",
    "largest_cluster": "size of the largest connected cluster", "crossing_probability": "chance that a path crosses",
    "prey_growth": "growth rate of the prey", "capacity": "food limit of the prey", "handling": "time to eat one prey",
    "hunting": "attack rate of the predators",
    "predator_death": "death rate of predators", "conversion": "predators gained per prey eaten",
    "prey_mean": "mean number of prey", "predator_mean": "mean number of predators", "prey_swing": "size of the prey cycles",
    "arrival": "arrival rate", "service": "service rate of one server", "servers": "number of servers (fixed only)",
    "irregularity": "irregularity of service times", "mean_wait": "mean waiting time",
    "samples": "training examples", "features": "number of features", "noise": "noise in the labels",
    "learning_rate": "learning rate", "passes": "training steps", "shrinkage": "weight decay",
    "excess_error": "error on unseen data beyond the noise", "test_error": "error on unseen data",
    "caution": "how strongly people avoid contact when cases are high",
    "memory": "delay in days before people notice the number of cases",
    "pairwise": "strength of spreading between pairs", "group": "strength of spreading through groups of three",
    "seeded": "share infected at the start",
}
WHOLE = {"servers"}          # steps of one: may be fixed, not varied
BLOCKS = {f.__name__: f for f in (epidemic, travelling_epidemic, random_walk, reaction_front, oscillators, percolation,
                                  predator_prey, waiting_line, learner, behaving_epidemic,
                                  group_contagion)}


def validate(name: str):
    """Run a simulator against theory. One result per known case."""
    out = []
    for settings, output, expected, tolerance, basis in CATALOGUE[name]["known"]:
        value, target = BLOCKS[name](**settings)[output], expected()
        out.append({"setting": ", ".join("{}={:.4g}".format(k, v) for k, v in settings.items()), "output": output,
                    "expected": target, "tolerance": tolerance, "got": value, "basis": basis,
                    "ok": abs(value - target) <= tolerance})
    return out
