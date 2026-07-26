"""
=============================================================================
  PHASE 2 — LATERAL MOVEMENT PREDICTION ENGINE
  "The Chess Match" : Adversarial Path Prediction Module
=============================================================================

  Integrates with the Phase 1 Isolation Forest pipeline (pipeline.py) to
  predict the most probable attack path a compromised insider will take
  through the corporate network to reach the Admin Database.

  Architecture:
    1. Corporate network modeled as a weighted directed graph (NetworkX)
    2. Edge costs = f(privilege_escalation, firewall_resistance, ids_detection)
    3. A* search with a domain-specific heuristic finds the optimal attack path
    4. Threat severity scores from Phase 1 dynamically adjust edge weights

  Author : InnovaHack Team
  Version: 2.0 — Phase 2 (Lateral Movement)
=============================================================================
"""

import heapq
import math
from dataclasses import dataclass, field
from typing import Optional

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd


# ============================================================================
#   SECTION 1 — NETWORK TOPOLOGY DEFINITION
# ============================================================================

@dataclass
class NetworkZone:
    """Represents a logical zone/node in the corporate network."""
    name: str
    zone_type: str          # 'workstation' | 'server' | 'database' | 'gateway'
    privilege_level: int    # 0 (guest) → 10 (domain admin)
    is_honeypot: bool = False
    compromised: bool = False

    def __hash__(self):
        return hash(self.name)


@dataclass
class AttackEdge:
    """Represents a traversable connection between two network zones."""
    source: str
    target: str
    privilege_required: int      # Minimum privilege level to traverse
    firewall_resistance: float   # 0.0 (open) → 1.0 (hardened)
    ids_detection_prob: float    # Probability of IDS catching this hop
    protocol: str = "TCP"        # Protocol used for lateral movement

    @property
    def composite_cost(self) -> float:
        """
        Composite traversal cost combining all resistance factors.

        Formula:
          cost = (privilege_required × 2.0)
               + (firewall_resistance × 5.0)
               + (-ln(1 - ids_detection) × 3.0)   ← penalizes high-detection edges

        The logarithmic IDS term ensures that near-certain detection
        (prob → 1.0) produces a cost approaching infinity, making those
        edges effectively impassable.
        """
        priv_cost = self.privilege_required * 2.0
        fw_cost = self.firewall_resistance * 5.0
        # Clamp to avoid log(0); detection_prob = 1.0 → cost = ∞
        clamped_detection = min(self.ids_detection_prob, 0.999)
        ids_cost = -math.log(1.0 - clamped_detection) * 3.0
        return priv_cost + fw_cost + ids_cost


def build_corporate_network() -> nx.DiGraph:
    """
    Constructs a realistic corporate network topology as a directed graph.

    Network Architecture:
    ┌──────────────────────────────────────────────────────────────────┐
    │  DMZ ZONE                                                       │
    │  ┌───────────┐     ┌──────────────┐                             │
    │  │ VPN       │────▶│ Web Server   │                             │
    │  │ Gateway   │     │ (Public)     │                             │
    │  └─────┬─────┘     └──────┬───────┘                             │
    │        │                  │                                      │
    ├────────┼──────────────────┼──────────────────────────────────────┤
    │  CORPORATE ZONE           │                                      │
    │        ▼                  ▼                                      │
    │  ┌───────────┐     ┌──────────────┐     ┌───────────────────┐   │
    │  │ User      │────▶│ File Server  │────▶│ Internal App      │   │
    │  │ Workstation│    │              │     │ Server            │   │
    │  └─────┬─────┘     └──────┬───────┘     └────────┬──────────┘   │
    │        │                  │                       │              │
    ├────────┼──────────────────┼───────────────────────┼──────────────┤
    │  RESTRICTED ZONE          │                       │              │
    │        ▼                  ▼                       ▼              │
    │  ┌───────────┐     ┌──────────────┐     ┌───────────────────┐   │
    │  │ Dev Server│────▶│ Domain       │────▶│ ★ ADMIN DATABASE  │   │
    │  │           │     │ Controller   │     │   (TARGET)        │   │
    │  └───────────┘     └──────────────┘     └───────────────────┘   │
    │                                                                  │
    │  ┌───────────────────┐                                          │
    │  │ 🍯 HONEYPOT       │  ← Phase 2 Deception Technology          │
    │  │ (Fake DB Backup)  │                                          │
    │  └───────────────────┘                                          │
    └──────────────────────────────────────────────────────────────────┘
    """
    G = nx.DiGraph()

    # --- Define Network Zones (Nodes) ---
    zones = [
        NetworkZone("VPN Gateway",         "gateway",     1),
        NetworkZone("User Workstation",    "workstation",  2),
        NetworkZone("Web Server",          "server",       2),
        NetworkZone("File Server",         "server",       3),
        NetworkZone("Internal App Server", "server",       5),
        NetworkZone("Dev Server",          "server",       6),
        NetworkZone("Domain Controller",   "server",       8),
        NetworkZone("Admin Database",      "database",    10),
        # Honeypot — appears as high-value target to lure attackers
        NetworkZone("Backup DB (Honeypot)", "database",    7, is_honeypot=True),
    ]

    for zone in zones:
        G.add_node(zone.name, **{
            "zone_type":       zone.zone_type,
            "privilege_level": zone.privilege_level,
            "is_honeypot":     zone.is_honeypot,
            "compromised":     zone.compromised,
        })

    # --- Define Attack Edges (Connections) ---
    # Each edge models a real lateral movement technique
    edges = [
        # DMZ → Corporate (initial foothold)
        AttackEdge("VPN Gateway",       "User Workstation",    1, 0.2, 0.10, "SSH"),
        AttackEdge("VPN Gateway",       "Web Server",          1, 0.3, 0.15, "HTTPS"),

        # Corporate lateral movement
        AttackEdge("User Workstation",  "File Server",         2, 0.3, 0.20, "SMB"),
        AttackEdge("User Workstation",  "Dev Server",          4, 0.5, 0.40, "SSH"),
        AttackEdge("User Workstation",  "Internal App Server", 3, 0.4, 0.25, "HTTPS"),
        AttackEdge("Web Server",        "File Server",         2, 0.2, 0.15, "HTTP"),
        AttackEdge("Web Server",        "Internal App Server", 3, 0.4, 0.30, "HTTPS"),

        # Corporate → Restricted (privilege escalation required)
        AttackEdge("File Server",       "Domain Controller",   5, 0.7, 0.60, "LDAP"),
        AttackEdge("File Server",       "Internal App Server", 3, 0.3, 0.20, "TCP"),
        AttackEdge("Internal App Server","Domain Controller",  5, 0.6, 0.55, "LDAP"),
        AttackEdge("Internal App Server","Dev Server",         4, 0.4, 0.35, "SSH"),
        AttackEdge("Dev Server",        "Domain Controller",   6, 0.5, 0.50, "RDP"),

        # Restricted → Target (final approach)
        AttackEdge("Domain Controller", "Admin Database",      8, 0.9, 0.80, "SQL"),
        AttackEdge("Dev Server",        "Admin Database",      7, 0.8, 0.70, "SQL"),

        # Honeypot trap — looks easy, but is a decoy
        AttackEdge("File Server",       "Backup DB (Honeypot)", 3, 0.1, 0.05, "SQL"),
        AttackEdge("Dev Server",        "Backup DB (Honeypot)", 3, 0.1, 0.05, "SQL"),
    ]

    for edge in edges:
        G.add_edge(edge.source, edge.target, **{
            "privilege_required":  edge.privilege_required,
            "firewall_resistance": edge.firewall_resistance,
            "ids_detection_prob":  edge.ids_detection_prob,
            "protocol":           edge.protocol,
            "composite_cost":     edge.composite_cost,
        })

    return G


# ============================================================================
#   SECTION 2 — A* SEARCH : ADVERSARIAL PATH PREDICTION
# ============================================================================

def _heuristic(G: nx.DiGraph, current: str, goal: str) -> float:
    """
    Admissible A* heuristic based on privilege-level difference.

    The heuristic estimates the minimum remaining cost as the difference
    in privilege levels between current node and goal, scaled by the
    minimum possible per-hop privilege cost (2.0).

    This is admissible because:
      - Each hop costs at LEAST (privilege_required × 2.0)
      - The privilege gap must be bridged, so the estimate never overshoots
    """
    current_priv = G.nodes[current].get("privilege_level", 0)
    goal_priv = G.nodes[goal].get("privilege_level", 0)
    priv_gap = max(0, goal_priv - current_priv)
    return priv_gap * 2.0


@dataclass(order=True)
class _PQEntry:
    """Priority queue entry for A* with tiebreaking on insertion order."""
    f_score: float
    counter: int = field(compare=True)
    node: str = field(compare=False)
    g_score: float = field(compare=False)
    path: list = field(compare=False, default_factory=list)


def astar_lateral_movement(
    G: nx.DiGraph,
    source: str,
    target: str,
    threat_severity: float = 0.0,
) -> Optional[dict]:
    """
    A* search predicting the optimal lateral movement path through
    the corporate network from a compromised source node to the target.

    Parameters
    ----------
    G : nx.DiGraph
        The corporate network graph with composite_cost edge weights.
    source : str
        The compromised node (e.g., "User Workstation").
    target : str
        The attack objective (e.g., "Admin Database").
    threat_severity : float
        Severity score from Phase 1 Isolation Forest (0–100).
        Higher severity → lower effective edge costs (skilled attacker
        can bypass defenses more easily).

    Returns
    -------
    dict or None
        {
          "path": [...],
          "total_cost": float,
          "hops": int,
          "traversal_details": [...],
          "risk_assessment": str,
          "detection_probability": float,
        }
        Returns None if no path exists.

    Algorithm
    ---------
    Standard A* with:
      - g(n) = accumulated composite cost from source
      - h(n) = privilege-gap heuristic (admissible)
      - f(n) = g(n) + h(n)
      - Severity modifier: cost *= (1 - severity/200)
        A severity of 100 halves costs (skilled attacker bypasses easier)
    """
    if source not in G or target not in G:
        raise ValueError(f"Node '{source}' or '{target}' not found in network graph.")

    # Severity modifier: higher threat → lower effective resistance
    # severity=0 → modifier=1.0 (full cost), severity=100 → modifier=0.5
    severity_modifier = 1.0 - (threat_severity / 200.0)

    # Priority queue: (f_score, counter, node, g_score, path)
    counter = 0
    start_entry = _PQEntry(
        f_score=_heuristic(G, source, target),
        counter=counter,
        node=source,
        g_score=0.0,
        path=[source],
    )
    open_set = [start_entry]
    visited = set()

    while open_set:
        current = heapq.heappop(open_set)

        if current.node == target:
            # --- Build result ---
            traversal_details = []
            detection_escape_prob = 1.0  # P(evading ALL detection along path)

            for i in range(len(current.path) - 1):
                src, dst = current.path[i], current.path[i + 1]
                edge_data = G.edges[src, dst]
                ids_prob = edge_data["ids_detection_prob"]
                detection_escape_prob *= (1.0 - ids_prob)

                traversal_details.append({
                    "hop":               i + 1,
                    "from":              src,
                    "to":                dst,
                    "protocol":          edge_data["protocol"],
                    "privilege_required": edge_data["privilege_required"],
                    "firewall_resist":   edge_data["firewall_resistance"],
                    "ids_detection":     f"{ids_prob:.0%}",
                    "hop_cost":          round(edge_data["composite_cost"] * severity_modifier, 2),
                })

            overall_detection_prob = 1.0 - detection_escape_prob

            # Risk assessment thresholds
            if overall_detection_prob >= 0.90:
                risk = "LOW — High probability of detection along this path"
            elif overall_detection_prob >= 0.60:
                risk = "MEDIUM — Moderate detection coverage, path is viable"
            elif overall_detection_prob >= 0.30:
                risk = "HIGH — Weak detection coverage, path is exploitable"
            else:
                risk = "CRITICAL — Near-zero detection probability, immediate action required"

            return {
                "path":                  current.path,
                "total_cost":            round(current.g_score, 2),
                "hops":                  len(current.path) - 1,
                "traversal_details":     traversal_details,
                "risk_assessment":       risk,
                "detection_probability": round(overall_detection_prob, 4),
                "severity_modifier":     round(severity_modifier, 2),
            }

        if current.node in visited:
            continue
        visited.add(current.node)

        # Expand neighbors
        for neighbor in G.successors(current.node):
            if neighbor in visited:
                continue

            # Skip honeypots in pathfinding (attacker doesn't know it's a trap)
            # This models the adversary's INTENDED path, not the decoy diversion
            if G.nodes[neighbor].get("is_honeypot", False):
                continue

            edge_data = G.edges[current.node, neighbor]
            edge_cost = edge_data["composite_cost"] * severity_modifier
            tentative_g = current.g_score + edge_cost
            h = _heuristic(G, neighbor, target)

            counter += 1
            entry = _PQEntry(
                f_score=tentative_g + h,
                counter=counter,
                node=neighbor,
                g_score=tentative_g,
                path=current.path + [neighbor],
            )
            heapq.heappush(open_set, entry)

    return None  # No path exists


# ============================================================================
#   SECTION 3 — PHASE 1 INTEGRATION (ISOLATION FOREST BRIDGE)
# ============================================================================

def get_flagged_threats(csv_path: str = "scored_threats.csv") -> pd.DataFrame:
    """
    Load Phase 1 output and extract active insider threats.

    Returns only users flagged as anomalous (is_anomaly_pred == 1)
    with their peak severity score across the observation window.
    """
    df = pd.read_csv(csv_path)
    threats = df[df["is_anomaly_pred"] == 1].copy()

    # Aggregate: get the peak severity per user
    threat_summary = (
        threats
        .groupby("user_id")
        .agg(
            peak_severity=("severity_score", "max"),
            anomaly_type=("anomaly_type", "first"),
            incident_count=("is_anomaly_pred", "sum"),
        )
        .reset_index()
        .sort_values("peak_severity", ascending=False)
    )
    return threat_summary


def predict_lateral_paths(
    G: nx.DiGraph,
    threat_df: pd.DataFrame,
    entry_node: str = "User Workstation",
    target_node: str = "Admin Database",
) -> list[dict]:
    """
    For each flagged insider threat, predict their most likely
    lateral movement path to the Admin Database.

    Uses the attacker's severity score from Phase 1 to modulate
    the difficulty of traversal (higher severity = more capable attacker).
    """
    predictions = []

    for _, row in threat_df.iterrows():
        user_id = row["user_id"]
        severity = row["peak_severity"]
        anomaly_type = row["anomaly_type"]

        result = astar_lateral_movement(
            G, entry_node, target_node, threat_severity=severity
        )

        if result:
            predictions.append({
                "user_id":                user_id,
                "anomaly_type":           anomaly_type,
                "severity_score":         severity,
                "predicted_path":         " → ".join(result["path"]),
                "total_traversal_cost":   result["total_cost"],
                "hop_count":              result["hops"],
                "detection_probability":  result["detection_probability"],
                "risk_level":             result["risk_assessment"],
                "traversal_details":      result["traversal_details"],
                "severity_modifier":      result["severity_modifier"],
            })

    return predictions


# ============================================================================
#   SECTION 4 — VISUALIZATION
# ============================================================================

def visualize_attack_path(
    G: nx.DiGraph,
    prediction: dict,
    save_path: str = "attack_path_visualization.png",
) -> None:
    """
    Render the corporate network graph with the predicted attack path
    highlighted in red, using a layered layout grouped by network zone.
    """
    fig, ax = plt.subplots(1, 1, figsize=(16, 10))
    fig.patch.set_facecolor("#0a0a1a")
    ax.set_facecolor("#0a0a1a")

    # --- Layered layout by zone ---
    zone_layers = {
        "VPN Gateway":           (0.0, 3.0),
        "Web Server":            (2.0, 3.0),
        "User Workstation":      (0.0, 2.0),
        "File Server":           (2.0, 2.0),
        "Internal App Server":   (4.0, 2.0),
        "Dev Server":            (0.0, 1.0),
        "Domain Controller":     (2.0, 1.0),
        "Admin Database":        (4.0, 1.0),
        "Backup DB (Honeypot)":  (1.0, 0.0),
    }
    pos = {node: zone_layers.get(node, (3.0, 0.0)) for node in G.nodes()}

    # Parse attack path
    attack_path = prediction["predicted_path"].split(" → ")
    attack_edges = [(attack_path[i], attack_path[i+1]) for i in range(len(attack_path)-1)]

    # --- Color nodes by type ---
    node_colors = []
    node_sizes = []
    for node in G.nodes():
        data = G.nodes[node]
        if node == "Admin Database":
            node_colors.append("#ff1744")   # Red — target
            node_sizes.append(1200)
        elif data.get("is_honeypot"):
            node_colors.append("#ffc400")   # Amber — honeypot
            node_sizes.append(900)
        elif node in attack_path:
            node_colors.append("#ff6d00")   # Orange — on attack path
            node_sizes.append(1000)
        else:
            node_colors.append("#00e5ff")   # Cyan — normal
            node_sizes.append(800)

    # --- Draw normal edges ---
    normal_edges = [e for e in G.edges() if e not in attack_edges]
    nx.draw_networkx_edges(
        G, pos, edgelist=normal_edges,
        edge_color="#334455", alpha=0.3, width=1.0,
        arrows=True, arrowsize=15, arrowstyle="-|>",
        connectionstyle="arc3,rad=0.1", ax=ax,
    )

    # --- Draw attack path edges (highlighted) ---
    nx.draw_networkx_edges(
        G, pos, edgelist=attack_edges,
        edge_color="#ff1744", alpha=0.9, width=3.0,
        arrows=True, arrowsize=25, arrowstyle="-|>",
        connectionstyle="arc3,rad=0.1", ax=ax,
    )

    # --- Draw nodes ---
    nx.draw_networkx_nodes(
        G, pos,
        node_color=node_colors, node_size=node_sizes,
        edgecolors="#ffffff", linewidths=1.5, alpha=0.95, ax=ax,
    )

    # --- Node labels ---
    labels = {}
    for node in G.nodes():
        priv = G.nodes[node]["privilege_level"]
        labels[node] = f"{node}\n[Priv: {priv}]"

    nx.draw_networkx_labels(
        G, pos, labels,
        font_size=7, font_color="white", font_weight="bold", ax=ax,
    )

    # --- Edge labels on attack path (protocol + cost) ---
    attack_edge_labels = {}
    for src, dst in attack_edges:
        data = G.edges[src, dst]
        attack_edge_labels[(src, dst)] = (
            f"{data['protocol']}\n"
            f"Cost: {data['composite_cost']:.1f}"
        )
    nx.draw_networkx_edge_labels(
        G, pos, attack_edge_labels,
        font_size=6, font_color="#ff8a80", ax=ax,
    )

    # --- Title and legend ---
    user_id = prediction["user_id"]
    risk = prediction["risk_level"]
    detection = prediction["detection_probability"]

    ax.set_title(
        f"LATERAL MOVEMENT PREDICTION — {user_id}\n"
        f"Path Risk: {risk}\n"
        f"Cumulative Detection Probability: {detection:.1%}",
        fontsize=13, fontweight="bold", color="white", pad=20,
    )

    legend_elements = [
        mpatches.Patch(color="#00e5ff", label="Normal Node"),
        mpatches.Patch(color="#ff6d00", label="Attack Path Node"),
        mpatches.Patch(color="#ff1744", label="Target (Admin DB)"),
        mpatches.Patch(color="#ffc400", label="Honeypot Decoy"),
        mpatches.Patch(color="#334455", label="Normal Edge"),
        mpatches.Patch(color="#ff1744", label="Predicted Attack Path"),
    ]
    ax.legend(
        handles=legend_elements, loc="lower left",
        facecolor="#1a1a2e", edgecolor="#334455",
        fontsize=8, labelcolor="white",
    )

    ax.axis("off")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor="#0a0a1a")
    plt.close()
    print(f"  [✓] Attack path visualization saved → {save_path}")


# ============================================================================
#   SECTION 5 — MAIN EXECUTION
# ============================================================================

def main():
    print("=" * 72)
    print("  PHASE 2 — LATERAL MOVEMENT PREDICTION ENGINE")
    print("  Adversarial Path Prediction using A* Search")
    print("=" * 72)

    # --- Step 1: Build the corporate network graph ---
    print("\n[1/4] Building corporate network topology...")
    G = build_corporate_network()
    print(f"       Network: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    print(f"       Honeypots deployed: {sum(1 for _, d in G.nodes(data=True) if d.get('is_honeypot'))}")

    # --- Step 2: Load Phase 1 flagged threats ---
    print("\n[2/4] Loading Phase 1 threat intelligence (scored_threats.csv)...")
    threat_df = get_flagged_threats()
    print(f"       Flagged insiders: {len(threat_df)}")
    print(threat_df.to_string(index=False))

    # --- Step 3: Predict lateral movement for each threat ---
    print("\n[3/4] Running A* lateral movement prediction...")
    predictions = predict_lateral_paths(G, threat_df)

    print("\n" + "=" * 72)
    print("  THREAT INTELLIGENCE REPORT — PREDICTED ATTACK PATHS")
    print("=" * 72)

    for pred in predictions:
        print(f"\n  ┌─── SUBJECT: {pred['user_id']} ───────────────────────────")
        print(f"  │ Anomaly Type     : {pred['anomaly_type']}")
        print(f"  │ Severity Score   : {pred['severity_score']}")
        print(f"  │ Severity Modifier: ×{pred['severity_modifier']} (cost reduction for skilled attacker)")
        print(f"  │")
        print(f"  │ PREDICTED PATH   : {pred['predicted_path']}")
        print(f"  │ Total Cost       : {pred['total_traversal_cost']}")
        print(f"  │ Hop Count        : {pred['hop_count']}")
        print(f"  │ Detection Prob   : {pred['detection_probability']:.1%}")
        print(f"  │ Risk Assessment  : {pred['risk_level']}")
        print(f"  │")
        print(f"  │ HOP-BY-HOP BREAKDOWN:")
        for hop in pred["traversal_details"]:
            print(f"  │   [{hop['hop']}] {hop['from']} ──({hop['protocol']})──▶ {hop['to']}")
            print(f"  │       Privilege: {hop['privilege_required']}  |  "
                  f"Firewall: {hop['firewall_resist']:.0%}  |  "
                  f"IDS: {hop['ids_detection']}  |  "
                  f"Cost: {hop['hop_cost']}")
        print(f"  └──────────────────────────────────────────────────────\n")

    # --- Step 4: Visualize the highest-severity threat's path ---
    print("[4/4] Generating attack path visualization...")
    if predictions:
        # Visualize the most dangerous insider's predicted path
        most_dangerous = predictions[0]
        visualize_attack_path(G, most_dangerous)

        # Also export predictions to CSV for the dashboard
        export_df = pd.DataFrame([{
            "user_id":               p["user_id"],
            "anomaly_type":          p["anomaly_type"],
            "severity_score":        p["severity_score"],
            "predicted_path":        p["predicted_path"],
            "traversal_cost":        p["total_traversal_cost"],
            "hops":                  p["hop_count"],
            "detection_probability": p["detection_probability"],
            "risk_level":            p["risk_level"],
        } for p in predictions])
        export_df.to_csv("lateral_movement_predictions.csv", index=False)
        print("  [✓] Predictions exported → lateral_movement_predictions.csv")

    print("\n" + "=" * 72)
    print("  PHASE 2 COMPLETE — Lateral movement paths predicted.")
    print("  Feed 'lateral_movement_predictions.csv' into the dashboard.")
    print("=" * 72)


if __name__ == "__main__":
    main()
