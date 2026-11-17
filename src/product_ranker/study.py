"""Run the learning experiments using dataset answers as simulated feedback.

contexts makes a small choice list for each query. play chooses one product,
reveals its reward, and optionally updates a learner. run_bandit_study organizes
training, validation, and separate kinds of testing.

The simulator knows labels so it can measure mistakes. The learner sees only
product features before choosing, and only the chosen reward afterward. These
are relevance-label rewards, not real customer clicks. Normal rank requests
never call this file to explore or learn from real users.
"""

import hashlib
import random
from copy import deepcopy
from statistics import fmean

from .artifacts import write_json
from .bandits import (
    LinearBandit,
    LoggedDecision,
    epsilon_distribution,
    estimate_policy,
    ope_intervals,
    sample_action,
)
from .metrics import GAINS


def contexts(rows, x, scores, mean, scale):
    """Make one small choice problem for every query.

    rows, x and scores describe the same pairs in the same order. x is the feature
    table; scores comes from the fixed supervised model. mean/scale are training
    column averages/spreads. Use the top three scored products as possible choices.

    Return case dictionaries with choice features, product IDs, rewards and the
    best labelled reward in the full judged list. Only the feature table goes to
    the learner's choose() method. No learner is updated here.
    """

    import numpy as np

    # Step 1: group row NUMBERS by query. Using positions keeps row text,
    # feature numbers, and model scores matched even after sorting.
    grouped = {}
    for i, row in enumerate(rows):
        # Create a list for this query if it has none yet, then add this row
        # position i. setdefault returns the existing list on later rows.
        grouped.setdefault(row["group"], []).append(i)
    result = []
    for key, indices in grouped.items():
        order = sorted(indices, key=lambda i: (-scores[i], str(rows[i]["product_id"])))
        # Step 2: take at most the first three positions. Do not use labels to
        # choose which products are offered: that would give the learner the answers.
        pool = order[:3]
        # Step 3: attach the fixed model score as another feature column.
        # Subtract training means and divide by training spreads to get comparable
        # units.
        values = np.column_stack([x[pool], scores[pool]])
        z = np.clip((values - mean) / scale, -5, 5)
        # clip above keeps unusual feature values between -5 and 5. Add a column
        # of ones, allowing the learner to learn a constant starting reward too.
        # phi is the name used for this final action-feature table.
        phi = np.column_stack([z, np.ones(len(z))])
        # Keep each row's length at most one. norm calculates row lengths;
        # keepdims=True leaves them as a column so NumPy divides each whole row by
        # its own length. /= updates the table in place.
        phi /= np.maximum(1, np.linalg.norm(phi, axis=1, keepdims=True))
        # Step 4: keep labels in the simulator case, not in the feature table.
        # full_oracle is the best known reward over ALL judged candidates. It helps
        # us notice if the three-product pool missed a better product.
        result.append(
            {
                "key": hashlib.sha256(key.encode()).hexdigest(),
                "features": phi,
                "rewards": [GAINS[rows[i]["esci_label"]] for i in pool],
                "ids": [str(rows[i]["product_id"]) for i in pool],
                "full_oracle": max(GAINS[rows[i]["esci_label"]] for i in order),
            }
        )
    return result


def play(policy, cases, *, seed, epsilon=0.0, update=True):
    """Run one sequence of simulated choices and record what happens.

    policy is a learner, or None for always preferring the first ranked product.
    cases comes from contexts. seed repeats the order/random draws. epsilon sets
    random trying; update says whether the chosen reward changes the learner.

    Return a list of records: chosen ID, chance of that choice, reward and running
    totals. A passed learner changes only if update=True. Callers use copies when
    they need to keep an earlier trained learner untouched.
    """

    rng = random.Random(seed)
    # Copy the outer list before shuffling so other experiments keep their
    # input order. Shuffling is a test setup, not a claim to model real time.
    ordered = list(cases)
    rng.shuffle(ordered)
    reward_sum, regret_sum, trace = 0.0, 0.0, []
    for case in ordered:
        phi = case["features"]
        # First choose the preferred row using FEATURES ONLY. Then epsilon may
        # try another row. Row 0 means the fixed ranker's first product.
        chosen = 0 if policy is None else policy.choose(phi)
        probability = epsilon_distribution(len(phi), chosen, epsilon)
        action = sample_action(probability, rng)
        # Only AFTER selecting action do we reveal its dataset-based reward.
        # Pass just this row/reward to update, never all the known labels.
        reward = case["rewards"][action]
        if update and policy is not None:
            policy.update(phi[action], reward)
        reward_sum += reward
        # Regret is the reward we missed compared with the best option in THIS
        # choice pool. Only the evaluator can read all rewards for this calculation.
        regret_sum += max(case["rewards"]) - reward
        # Save the real chance of the chosen action, including both random and
        # usual selection. first_bad marks C/I choices in this label-based simulation.
        trace.append(
            {
                "context_id": case["key"],
                "chosen_id": case["ids"][action],
                "propensity": probability[action],
                "reward": reward,
                "first_bad": reward <= 0.01,
                "cumulative_reward": reward_sum,
                "cumulative_regret": regret_sum,
            }
        )
    return trace


def run_bandit_study(rows_by_split, x_by_split, scores_by_split, output, seeds):
    """Organize the simulated study and save its actual results.

    The three *_by_split dictionaries hold matching train/validation/test data.
    output is a new experiment's existing folder; seeds controls repeated draws.
    Learn feature scaling from training, try two exploration strengths, and choose
    one using validation. Test copies can then keep learning as they receive
    rewards.

    Separately generate an old-rule log and evaluate fixed new rules using OPE.
    Do not update those fixed rules from this log. Write per-seed logs and summary
    JSON; return the summary. No real-user feedback or live deployment is involved.
    """

    import numpy as np

    # Step 1: calculate column averages/spreads from TRAINING data only.
    # A spread near zero becomes 1 so later division cannot explode or divide by zero.
    train_values = np.column_stack([x_by_split["train"], scores_by_split["train"]])
    mean, scale = train_values.mean(axis=0), train_values.std(axis=0)
    scale[scale < 1e-9] = 1
    cases = {
        s: contexts(rows_by_split[s], x_by_split[s], scores_by_split[s], mean, scale)
        for s in rows_by_split
    }
    dimensions = len(mean) + 1
    choices = []
    # Step 2: try two uncertainty-bonus strengths. deepcopy makes independent
    # copies of tables/state; validation can update its copy without changing the
    # training-only learner we will later evaluate.
    for alpha in (0.1, 1.0):
        candidate = LinearBandit(dimensions, alpha=alpha)
        play(candidate, cases["train"], seed=seeds[0])
        validation_trace = play(deepcopy(candidate), cases["validation"], seed=seeds[0])
        choices.append((fmean(t["reward"] for t in validation_trace), candidate))
    ucb = max(choices, key=lambda pair: pair[0])[1]
    # The comparison learner has no uncertainty bonus. Instead, epsilon=.1
    # tries random products 10% of the time. It still learns from chosen rewards only.
    greedy = LinearBandit(dimensions, alpha=0)
    play(greedy, cases["train"], seed=seeds[0], epsilon=0.1)
    summary = {
        "reward_source": "ESCI direct-gain simulation, not clicks",
        "selected_alpha": ucb.alpha,
        "logging_epsilon": 0.2,
        "pool_oracle_gap": fmean(c["full_oracle"] - max(c["rewards"]) for c in cases["test"]),
        "seeds": [],
    }
    # Step 3: for each seed, test fresh COPIES of the trained learners. Their
    # test sequence can update them after each observed reward. These repeated
    # simulations do not create independent new customer data.
    for seed in seeds:
        seed_result = {"seed": seed, "prequential": {}, "frozen_ope": {}}
        for name, policy, epsilon in (
            ("static", None, 0),
            ("epsilon_greedy", greedy, 0.1),
            ("linucb", ucb, 0),
        ):
            trace = play(deepcopy(policy), cases["test"], seed=seed, epsilon=epsilon)
            write_json(output / f"simulation-{name}-{seed}.json", trace)
            seed_result["prequential"][name] = {
                "contexts": len(trace),
                "mean_reward": fmean(t["reward"] for t in trace),
                "regret": trace[-1]["cumulative_regret"],
                "first_bad_rate": fmean(t["first_bad"] for t in trace),
            }
        # Step 4: make a separate log from a known rule with 20% random trying.
        # The seed offset keeps these draws separate from the adaptive test above.
        # The fixed target learners are not updated by these log records.
        rng = random.Random(seed + 10000)
        logged = []
        for case in cases["test"]:
            mu = epsilon_distribution(len(case["ids"]), 0, 0.2)
            action = sample_action(mu, rng)
            # qhat means predicted rewards. Use the learned MEAN, not its uncertainty
            # bonus. Limit predictions to the simulator's reward range, then make a
            # tuple.
            qhat = tuple(np.clip(ucb.means(case["features"]), 0, 1).tolist())
            logged.append((case, action, mu, qhat))
        for name, policy in (("static", None), ("frozen_linucb", ucb)):
            events, values = [], []
            for case, action, mu, qhat in logged:
                target_action = 0 if policy is None else policy.choose(case["features"])
                # This fixed rule always picks one action: its chances are 1 for that
                # row
                # and 0 for all others. pi is the new-rule list; mu is the old-rule
                # list.
                pi = tuple(float(i == target_action) for i in range(len(mu)))
                events.append(
                    LoggedDecision(
                        f"{seed}:{case['key']}",
                        action,
                        case["rewards"][action],
                        mu,
                        pi,
                        qhat,
                        tuple(case["ids"]),
                    )
                )
                # The simulator knows what the fixed rule would receive, so we have a
                # reference value to check OPE estimates. This label access belongs to
                # the
                # evaluator, not to learning from the new log.
                values.append(case["rewards"][target_action])
            result = estimate_policy(events)
            # Estimate uncertainty per seed and target rule. Do not combine repeated
            # query contexts from several seeds as if they were different new users.
            result["intervals"] = ope_intervals(events, seed=seed)
            result["simulator_value"] = fmean(values)
            from dataclasses import asdict

            write_json(output / f"ope-log-{name}-{seed}.json", [asdict(e) for e in events])
            seed_result["frozen_ope"][name] = result
        summary["seeds"].append(seed_result)
    write_json(output / "bandit-summary.json", summary)
    return summary
