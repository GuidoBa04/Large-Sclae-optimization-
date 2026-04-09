import time

import gurobipy as gp
from gurobipy import GRB


def solve_mds_ilp_gurobi(
    graph: dict[int, set[int]],
    time_limit: float | None = None,
    log_output: bool = True,
    threads: int = 1,
):
    """
    Solve the Minimum Dominating Set problem with Gurobi.

    Parameters
    ----------
    graph : dict[int, set[int]]
        Closed-neighborhood graph representation.
    time_limit : float | None
        Time limit in seconds.
    log_output : bool
        Whether to display Gurobi logs.
    threads : int
        Number of Gurobi threads.

    Returns
    -------
    mdl : gurobipy.Model | None
        Solved Gurobi model, or None if no feasible solution was found.
    selected_nodes : list[int] | None
        Selected node indices in the local graph.
    objective_value : float | None
        Objective value of the best solution found.
    elapsed : float
        Solve time in seconds.
    """
    n = len(graph)
    start = time.time()

    with gp.Env(empty=True) as env:
        if not log_output:
            env.setParam("OutputFlag", 0)
        env.start()

        with gp.Model("MinimumDominatingSet", env=env) as mdl:
            if time_limit is not None:
                mdl.setParam("TimeLimit", time_limit)

            mdl.setParam("Threads", threads)

            y = mdl.addVars(n, vtype=GRB.BINARY, name="y")
            mdl.setObjective(gp.quicksum(y[i] for i in range(n)), GRB.MINIMIZE)

            for i in range(n):
                mdl.addConstr(
                    gp.quicksum(y[j] for j in graph[i]) >= 1,
                    name=f"cover_{i}",
                )

            mdl.optimize()
            elapsed = time.time() - start

            if mdl.Status not in {GRB.OPTIMAL, GRB.TIME_LIMIT, GRB.SUBOPTIMAL}:
                return None, None, None, elapsed

            if mdl.SolCount == 0:
                return None, None, None, elapsed

            selected_nodes = [i for i in range(n) if y[i].X > 0.5]
            return mdl, selected_nodes, float(mdl.ObjVal), elapsed
        

def solve_mds_ilp_gurobi_with_budget(
    graph,
    max_du,
    time_limit=None,
    log_output=True,
    threads=1
):
    import time
    import gurobipy as gp
    from gurobipy import GRB

    n = len(graph)
    start = time.time()

    with gp.Env(empty=True) as env:
        if not log_output:
            env.setParam("OutputFlag", 0)
        env.start()

        with gp.Model("MDS_weighted", env=env) as mdl:
            if time_limit is not None:
                mdl.setParam("TimeLimit", time_limit)

            mdl.setParam("Threads", threads)

            y = mdl.addVars(n, vtype=GRB.BINARY)

            # objectif inchangé
            mdl.setObjective(gp.quicksum(y[i] for i in range(n)), GRB.MINIMIZE)

            # couverture
            for i in range(n):
                mdl.addConstr(gp.quicksum(y[j] for j in graph[i]) >= 1)

            # contrainte de budget
            mdl.addConstr(gp.quicksum(y[i] for i in range(n)) <= max_du)

            mdl.optimize()
            elapsed = time.time() - start

            if mdl.SolCount == 0:
                return None, None, None, elapsed

            selected = [i for i in range(n) if y[i].X > 0.5]

            return mdl, selected, mdl.ObjVal, elapsed