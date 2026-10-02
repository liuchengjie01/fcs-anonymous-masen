
import json
import os

from anthropic import APIError
import anthropic
import httpx
from matplotlib import pyplot as plt
import numpy as np
from openai import OpenAI

def openai_call():
    model_name = "gemini-2.5-pro"

    client = OpenAI(
        api_key="",
        base_url=""
    )


    prompt = "How many dog categories in the earth ?"

    content_list = [
        {
            "type": "text", 
            "text": prompt
        }
    ]
    try:
        response = client.chat.completions.create(
            model=model_name,
            messages=[
                {'role': 'user', 'content': content_list}
            ],
            max_tokens=2048,
            top_p=1.0,
            temperature=0.0
        )
    except APIError as ae:
        print(f'API error, e: {ae}')
    except httpx.HTTPStatusError as hse:
        print(f'gemini http error, e: {hse}')
    except Exception as e:
        print(f'gemini error, e: {e}')


    print(f'resp: {response.choices[0].message.content}')

def anthropic_call():
    model = anthropic.Anthropic(api_key="", base_url="")
    completion = model.messages.create(
        model="claude-opus-4-7",
        system="You are a assistant.",
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "How many dogs in the earth ?"},
                ],
            }
        ],
        max_tokens=1024
    )
    if isinstance(completion.content[0], anthropic.types.thinking_block.ThinkingBlock):
        response = completion.content[1].text
    else:
        response = completion.content[0].text
    print(f'resp: {response}')


def plot_five_normals(arr1, arr2, arr3, arr4, arr5,
                      labels=None,
                      colors=None,
                      bins=30,
                      show_hist=False,
                      xlim=None,               # ★ ： (-10, 10)
                      figsize=(11, 6)):
    # ----------  ----------
    groups = [np.asarray(a, dtype=float).ravel()
              for a in (arr1, arr2, arr3, arr4, arr5)]

    for i, g in enumerate(groups, 1):
        if g.size < 2:
            raise ValueError(f" {i}  < 2， ddof=1 ")

    if labels is None:
        labels = [f"group{i}" for i in range(1, 6)]
    if colors is None:
        colors = ["#2b5c8f", "#5D9CEC", "#2E7D32", "#C0392B", "#6C5CE7"]

    # ----------  μ、σ（ddof=1，） ----------
    stats = []
    for g, lab in zip(groups, labels):
        mu = g.mean()
        sigma = g.std(ddof=1)          # ★ ，
        stats.append({"label": lab, "mu": mu, "sigma": sigma, "n": g.size})

    # ----------  x  ----------
    if xlim is not None:
        x_min, x_max = xlim
    else:
        x_min = min(s["mu"] - 4 * s["sigma"] for s in stats)
        x_max = max(s["mu"] + 4 * s["sigma"] for s in stats)
    x = np.linspace(x_min, x_max, 600)

    # ----------  ----------
    fig, ax = plt.subplots(figsize=figsize)

    for g, s, c in zip(groups, stats, colors):
        mu, sigma, lab = s["mu"], s["sigma"], s["label"]

        #  pdf
        pdf = (1 / (sigma * np.sqrt(2 * np.pi))) * \
              np.exp(-((x - mu) ** 2) / (2 * sigma ** 2))

        # 
        ax.plot(x, pdf, color=c, lw=2,
                label=f"{lab}: μ={mu:.3f}, σ={sigma:.3f}")

        # （density=True  pdf ）
        if show_hist:
            ax.hist(g, bins=bins, density=True,
                    color=c, alpha=0.15)

        # 
        ax.axvline(mu, color=c, linestyle="--", lw=1.5, alpha=0.9)

        # 
        y_top = (1 / (sigma * np.sqrt(2 * np.pi)))  # 
        ax.annotate(f"μ={mu:.3f}",
                    xy=(mu, y_top),
                    xytext=(5, 6), textcoords="offset points",
                    color=c, fontsize=10, fontweight="bold",
                    ha="left", va="bottom")

    # ----------  ----------
    if xlim is not None:
        ax.set_xlim(*xlim)               # ★ 
    ax.set_xlabel("Reconstruction Score", fontsize=16)
    ax.set_ylabel("Probability Density", fontsize=16)
    # ax.set_title("Five normal distributions (μ, σ estimated with ddof=1)")
    ax.legend(loc="upper right", fontsize=10)
    ax.tick_params(axis="both", labelsize=13)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("fig\\ood.png", dpi=300, bbox_inches="tight")
    plt.show()

    return stats


import numpy as np

def remove_outliers_iter_sigma(arr, k=1.5, ddof=1, max_iter=20, tol=1e-9):
    """
     μ ± kσ ：
    1.  μ、σ  [μ-kσ, μ+kσ]
    2. 
    3. ， max_iter

    
    ----
    arr : 
    k   : ， 1.5 / 2 / 3
    ddof: 1 = （）
    """
    data = np.asarray(arr, dtype=float).ravel()
    prev_n = -1

    for _ in range(max_iter):
        if data.size < 2:
            break
        mu = data.mean()
        sigma = data.std(ddof=ddof)
        if sigma == 0:
            break

        low, high = mu - k * sigma, mu + k * sigma
        new_data = data[(data >= low) & (data <= high)]

        if new_data.size == prev_n:
            break
        prev_n = new_data.size
        if new_data.size == data.size:
            break
        data = new_data

    return data

def remove_outliers_mad(arr, k=3.5):
    """
    k=3.5  ~99.9%，
    """
    arr = np.asarray(arr, dtype=float)
    med = np.median(arr)
    mad = np.median(np.abs(arr - med))
    if mad == 0:
        return arr
    # 1.4826  MAD  σ
    modified_z = 0.6745 * (arr - med) / mad
    return arr[np.abs(modified_z) <= k]

def robust_threshold(all_scores, k=1.5):
    q1, q3 = np.percentile(all_scores, [25, 75])
    iqr = q3 - q1
    lower_bound = q1 - 3.0 * iqr
    
    filtered_scores = [s for s in all_scores if s > lower_bound]
    
    return filtered_scores

def winsorize(all_scores, low_pct=0.5, high_pct=99.5):

    arr = np.asarray(all_scores, dtype=float).copy()
    lo, hi = np.percentile(arr, [low_pct, high_pct])
    arr[arr < lo] = lo
    arr[arr > hi] = hi
    return arr

def draw_ood_dist():
    data = []
    with open("ood_distribution.txt", 'r') as f:
        for line in f:
            if line.startswith('ood_') or line.startswith('benign') or line.startswith('mali'):
                continue
            else:
                data.append(line.strip())
    assert len(data) == 5
    arrs = []
    for i in range(5):
        arrs.append([float(item) for item in data[i].split()])
    arrs[0] = robust_threshold(arrs[0])
    arrs[2] = winsorize(arrs[2])
    # for i in range(1, 5):
    #     arrs[i] = remove_outliers_mad(arrs[i])
    g = np.asarray(arrs[2], dtype=float)   # malicious 

    base = np.asarray(arrs[0], dtype=float)
    mu0, s0 = base.mean(), base.std(ddof=1)

    arrs_norm = [(np.asarray(a, dtype=float) - mu0) / s0 for a in arrs]

    labels = ['ID-Val', 'ID-Benign', 'ID-Mal.', 'OOD-Benign', 'OOD-Mal.']
    plot_five_normals(arrs[0], arrs[1], arrs[2], arrs[3], arrs[4], labels, xlim=(-10, 10), show_hist=False)


def draw_ood():
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 12,
        "axes.linewidth": 0.9,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "hatch.linewidth": 0.8,
    })

    # ----------  ----------
    metrics    = ["BU ↑", "UA ↑", "ASR ↓"]
    no_defense = [81.25, 25.00, 62.5]
    ours       = [62.5,  18.75, 12.5]

    data   = [no_defense, ours]
    labels = ["No Defense", "MASen (Ours)"]

    # ---------- ： +  ----------
    face_colors = ["#f4c78a", "#a8d5ba"]          # 、
    hatches     = ["///",     "xxx"]              # 、
    edge_colors = ["#333333", "#333333"]

    # ----------  ----------
    x = np.arange(len(metrics))
    width = 0.32
    n = len(data)

    fig, ax = plt.subplots(figsize=(7, 4.5))

    for i, (vals, lab, fc, hc, ec) in enumerate(
            zip(data, labels, face_colors, hatches, edge_colors)):
        offset = (i - (n - 1) / 2) * width
        bars = ax.bar(x + offset, vals, width,
                    label=lab,
                    facecolor=fc,
                    edgecolor=ec,
                    linewidth=0.9,
                    hatch=hc)

        # （， 81.25%）
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2,
                    b.get_height() + 1.5,
                    f"{v:.2f}%",
                    ha="center", va="bottom",
                    fontsize=9, fontstyle="italic", fontweight="bold")

    # ----------  ----------
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontweight="bold", fontsize=12)
    ax.set_ylabel("Percentage (%)", fontsize=12)
    ax.set_ylim(0, 100)

    # 、
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # 
    ax.grid(axis="y", linestyle="--", alpha=0.4, linewidth=0.7)
    ax.set_axisbelow(True)

    # ---------- （、、） ----------
    ax.legend(loc="upper center",
            bbox_to_anchor=(0.5, 1.18),
            ncol=2,
            frameon=True,
            fancybox=True,
            edgecolor="#888888",
            fontsize=11)

    plt.tight_layout()
    plt.savefig("fig\\unseen_res.pdf", bbox_inches="tight")
    plt.savefig("fig\\unseen_res.png", dpi=300, bbox_inches="tight")
    plt.show()
if __name__ == "__main__":
    # anthropic_call()
    # multi_strategy()
    draw_ood_dist()