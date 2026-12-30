"""Does a planned experiment address an open problem? Labelled by hand before any
model saw them. "real": the sentence comes from a published abstract; the others
were written for this test, because few published problems fit a simulator.

A plan fits only if every part that makes the problem open is in the experiment
and at least one of them is varied."""

# (split, real, open problem, simulator, varied inputs, output, fits)
CASES = [
    ("dev", True, "An open question is whether the rDMP theory is capable of predicting the correct behavior of the SIRS model.",
     "epidemic", ["infection", "recovery"], "peak", False),
    ("dev", True, "Traditional compartmental models, while foundational in epidemiology, often fail to capture the spatial "
     "heterogeneity and time-varying dynamics of real-world outbreaks.", "epidemic", ["contacts", "hubs"], "attack", False),
    ("dev", True, "Understanding the feedback loop that links the spatiotemporal spread of infectious diseases and human "
     "behavior is an open problem.", "travelling_epidemic", ["transmission", "travel"], "attack", False),
    ("dev", True, "Recent studies highlight that traditional pairwise models fail to capture higher-order interactions in "
     "real-world disease spreading.", "epidemic", ["contacts", "hubs"], "attack", False),
    ("dev", True, "The combined role of host-mediated vector transport and long-range airline travel in the emergence of "
     "epidemics in non-endemic areas is poorly understood.", "travelling_epidemic", ["travel", "distance_decay"],
     "arrival_time", False),
    ("dev", False, "How the rate of losing immunity shapes the long-run level of infection remains unclear.",
     "epidemic", ["waning", "recovery"], "endemic", True),
    ("dev", False, "The role of transmission delays in the synchronisation of coupled oscillators is not well understood.",
     "oscillators", ["delay", "coupling"], "synchrony", True),
    ("dev", False, "Little is known about how spatially correlated pores change the connectivity of porous rock.",
     "percolation", ["correlation", "occupancy"], "crossing_probability", True),
    ("dev", False, "It is unclear how the variability of treatment times affects waiting in a clinic near full load.",
     "waiting_line", ["irregularity", "arrival"], "mean_wait", True),
    ("dev", False, "By how much restrictions on long-distance travel delay the arrival of an epidemic remains an open question.",
     "travelling_epidemic", ["travel_cut", "transmission"], "arrival_time", True),

    ("heldout", True, "The problem of traffic-driven epidemic spreading on correlated networks has not been addressed.",
     "epidemic", ["contacts", "hubs"], "attack", False),
    ("heldout", True, "Whether chaotic neural oscillators make a significant contribution to network behaviour and whether the "
     "dynamical richness of neural networks is sensitive to the dynamics of isolated neurons, still remain open questions.",
     "oscillators", ["coupling", "spread"], "synchrony", False),
    ("heldout", True, "The way in which these high-order interactions affect the collective behavior of a complex system is "
     "still an open question.", "oscillators", ["coupling", "linked"], "synchrony", False),
    ("heldout", True, "Whether the superconducting phase transition possesses percolation characteristics is a long-standing "
     "open question.", "percolation", ["occupancy", "correlation"], "largest_cluster", False),
    ("heldout", True, "The combined effects of warming and predators on prey population dynamics, and how this scales up to "
     "affect dispersal, remains poorly understood.", "predator_prey", ["prey_growth", "predator_death"], "prey_mean", False),
    ("heldout", True, "Many species of animals undergo senescence, impacting predator-prey relationships, yet how senescing prey "
     "adjust their risk-taking behavior is poorly understood.", "predator_prey", ["hunting", "prey_growth"], "prey_mean", False),
    ("heldout", True, "While deep learning models have shown promise, their ability to generalize across time remains poorly "
     "understood.", "learner", ["samples", "noise"], "test_error", False),
    ("heldout", True, "How cell proliferation impacts collective cell migration, and vice versa, remains largely unknown.",
     "reaction_front", ["growth", "diffusion"], "speed", True),
    ("heldout", False, "How uneven contact numbers change the benefit of vaccination for outbreak size is not known.",
     "epidemic", ["hubs", "vaccinated"], "attack", True),
    ("heldout", False, "To what extent an Allee effect slows the invasion of a species into empty habitat remains unclear.",
     "reaction_front", ["cooperation", "growth"], "speed", True),
    ("heldout", False, "Whether weight decay can compensate for label noise when training data are scarce is poorly understood.",
     "learner", ["shrinkage", "noise", "samples"], "excess_error", True),
    ("heldout", False, "How directional persistence of motile cells determines how far they spread is still debated.",
     "random_walk", ["persistence", "steps"], "mean_squared_distance", True),
    ("heldout", False, "How the time predators need to handle prey influences the size of population cycles is unresolved.",
     "predator_prey", ["handling", "capacity"], "prey_swing", True),
    ("heldout", False, "How infection rate and recovery rate matter is known; the effect of immunity that fades is not.",
     "epidemic", ["infection", "recovery"], "endemic", False),
]
