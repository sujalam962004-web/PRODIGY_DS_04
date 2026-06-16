"""
Twitter Sentiment Analysis – Social Media Opinion Mining
Dataset: Twitter Entity Sentiment (Kaggle)
"""

import re, warnings
from collections import Counter

import pandas as pd
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns

warnings.filterwarnings("ignore")
matplotlib.rcParams["figure.dpi"] = 130

# ─────────────────────────────────────────────
#  1. LOAD & CLEAN
# ─────────────────────────────────────────────
print("Loading data …")
df_train = pd.read_csv(r"C:\Users\SUJAL A M\Downloads\twitter_training.csv",   header=None,
                       names=["ID", "Topic", "Sentiment", "Text"])
df_val   = pd.read_csv(r"C:\Users\SUJAL A M\Downloads\twitter_validation.csv", header=None,
                       names=["ID", "Topic", "Sentiment", "Text"])
df = pd.concat([df_train, df_val], ignore_index=True).dropna(subset=["Text"])
df["Text"]    = df["Text"].astype(str)
df["TextLen"] = df["Text"].apply(lambda x: len(x.split()))

print(f"  Total tweets : {len(df):,}")
print(f"  Topics       : {df['Topic'].nunique()}")
print(f"  Sentiments   : {list(df['Sentiment'].unique())}")

# ─────────────────────────────────────────────
#  2. AGGREGATIONS
# ─────────────────────────────────────────────
SENTIMENTS = ["Positive", "Negative", "Neutral", "Irrelevant"]
COLORS = {
    "Positive":   "#0ec9a8",
    "Negative":   "#e6385e",
    "Neutral":    "#4f8ef7",
    "Irrelevant": "#f0a500",
}

overall = df["Sentiment"].value_counts().reindex(SENTIMENTS)

ts = (df.groupby(["Topic", "Sentiment"]).size()
        .unstack(fill_value=0)
        .reindex(columns=SENTIMENTS, fill_value=0))
ts["Total"]   = ts.sum(axis=1)
ts["PosRate"] = (ts["Positive"] / ts["Total"] * 100).round(1)
ts["NegRate"] = (ts["Negative"] / ts["Total"] * 100).round(1)
ts["Score"]   = ts["PosRate"] - ts["NegRate"]
ts = ts.sort_values("PosRate", ascending=False)

CAT = {
    "Tech & Social":   ["Microsoft","Facebook","Amazon","Google","Verizon","Nvidia"],
    "Gaming (AAA)":    ["CallOfDuty","CallOfDutyBlackopsColdWar","Battlefield",
                        "Cyberpunk2077","GrandTheftAuto(GTA)","RedDeadRedemption(RDR)","AssassinsCreed"],
    "Gaming (Online)": ["LeagueOfLegends","Dota2","Overwatch","ApexLegends","CS-GO",
                        "Fortnite","PlayerUnknownsBattlegrounds(PUBG)","Hearthstone"],
    "Sports Gaming":   ["MaddenNFL","FIFA","NBA2K"],
    "Hardware":        ["PlayStation5(PS5)","Xbox(Xseries)"],
    "Other":           ["TomClancysRainbowSix","TomClancysGhostRecon","WorldOfCraft",
                        "Borderlands","HomeDepot","johnson&johnson"],
}
def topic_cat(t):
    for cat, topics in CAT.items():
        if t in topics: return cat
    return "Other"
df["Category"] = df["Topic"].apply(topic_cat)

cat_pivot = (df.groupby(["Category","Sentiment"]).size()
               .unstack(fill_value=0)
               .reindex(columns=SENTIMENTS, fill_value=0))

STOP = {"i","me","my","we","you","he","she","they","it","is","are","was","be",
        "been","being","have","has","had","do","does","did","will","would","could",
        "should","may","might","to","of","in","for","on","with","at","by","from",
        "as","an","a","the","and","or","but","not","this","that","these","those",
        "so","if","then","than","when","who","what","where","how","all","just",
        "get","got","its","im","rt","amp","https","http","co","t","s","m","re",
        "ll","ve","2","1","3","4","5","via","pic","twitter","com"}

def top_words(texts, n=12):
    words = []
    for txt in texts:
        words += [w.lower() for w in re.findall(r"[a-zA-Z]{3,}", str(txt)) if w.lower() not in STOP]
    return Counter(words).most_common(n)

pos_words = top_words(df[df["Sentiment"]=="Positive"]["Text"])
neg_words = top_words(df[df["Sentiment"]=="Negative"]["Text"])

# ─────────────────────────────────────────────
#  3. THEME
# ─────────────────────────────────────────────
BG, PANEL, BORDER = "#070714", "#0e0e24", "#1e1e42"
TEXT_COL, MUTED, GRID_COL = "#d8d8f0", "#6868a0", "#1a1a38"

plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": PANEL,
    "axes.edgecolor": BORDER, "axes.labelcolor": TEXT_COL,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "text.color": TEXT_COL, "grid.color": GRID_COL,
    "grid.linestyle": "--", "grid.linewidth": 0.6,
    "font.family": "monospace",
})

def panel(ax):
    ax.set_facecolor(PANEL)
    for sp in ax.spines.values(): sp.set_edgecolor(BORDER)
    ax.grid(True, color=GRID_COL, linestyle="--", linewidth=0.6, alpha=0.8)
    ax.set_axisbelow(True)

# ─────────────────────────────────────────────
#  4. FIGURE
# ─────────────────────────────────────────────
fig = plt.figure(figsize=(22, 26), facecolor=BG)
fig.suptitle("Twitter Sentiment Analysis Dashboard",
             fontsize=20, fontweight="bold", color=TEXT_COL, y=0.995)

gs_main = gridspec.GridSpec(4, 2, figure=fig,
                             hspace=0.52, wspace=0.32,
                             top=0.975, bottom=0.04, left=0.06, right=0.97)

# ── A: Donut ──
ax_donut = fig.add_subplot(gs_main[0, 0])
ax_donut.set_facecolor(PANEL)
for sp in ax_donut.spines.values(): sp.set_visible(False)
ax_donut.set_xticks([]); ax_donut.set_yticks([])
vals  = [overall[s] for s in SENTIMENTS]
clrs  = [COLORS[s]  for s in SENTIMENTS]
wedges, texts, autotexts = ax_donut.pie(
    vals, labels=SENTIMENTS, autopct="%1.1f%%", startangle=90,
    colors=clrs, pctdistance=0.78,
    wedgeprops={"edgecolor": BG, "linewidth": 2.5, "width": 0.55},
    textprops={"color": TEXT_COL, "fontsize": 10},
)
for at in autotexts:
    at.set_color(BG); at.set_fontsize(8.5); at.set_fontweight("bold")
ax_donut.text(0,  0.08, f"{len(df):,}", ha="center", va="center",
              fontsize=18, fontweight="bold", color=TEXT_COL)
ax_donut.text(0, -0.18, "tweets", ha="center", va="center", fontsize=9, color=MUTED)
ax_donut.set_title("Overall Sentiment Distribution", fontsize=12, fontweight="bold",
                   color=TEXT_COL, pad=14)

# ── B: Box Plot ──
ax_box = fig.add_subplot(gs_main[0, 1])
panel(ax_box)
box_data = [df[df["Sentiment"]==s]["TextLen"].clip(upper=60).values for s in SENTIMENTS]
bp = ax_box.boxplot(box_data, patch_artist=True, notch=False, widths=0.55, showfliers=False,
                    medianprops={"color": "#fff", "linewidth": 2},
                    whiskerprops={"color": MUTED}, capprops={"color": MUTED},
                    boxprops={"linewidth": 1.5})
for patch, s in zip(bp["boxes"], SENTIMENTS):
    patch.set_facecolor(COLORS[s]); patch.set_alpha(0.85)
ax_box.set_xticklabels(SENTIMENTS, fontsize=10)
ax_box.set_ylabel("Words per Tweet", fontsize=10, labelpad=8)
ax_box.set_title("Tweet Length by Sentiment", fontsize=12, fontweight="bold",
                 color=TEXT_COL, pad=14)
ax_box.yaxis.grid(True, color=GRID_COL, linestyle="--", linewidth=0.6)

# ── C: Stacked Bar ──
ax_stk = fig.add_subplot(gs_main[1, :])
panel(ax_stk)
top20_topics = ts.head(20)
y_pos = np.arange(len(top20_topics))
left  = np.zeros(len(top20_topics))
for s in SENTIMENTS:
    vals_s = top20_topics[s].values / top20_topics["Total"].values * 100
    ax_stk.barh(y_pos, vals_s, left=left, color=COLORS[s],
                label=s, height=0.72, edgecolor=BG, linewidth=0.8)
    left += vals_s
ax_stk.set_yticks(y_pos)
ax_stk.set_yticklabels(top20_topics.index.tolist(), fontsize=9.5)
ax_stk.invert_yaxis()
ax_stk.set_xlabel("Percentage (%)", fontsize=10, labelpad=8)
ax_stk.set_title("Sentiment Breakdown by Topic — Top 20 (sorted by Positive Rate)",
                 fontsize=12, fontweight="bold", color=TEXT_COL, pad=12)
ax_stk.set_xlim(0, 100)
ax_stk.xaxis.set_major_formatter(mticker.PercentFormatter())
ax_stk.legend(handles=[mpatches.Patch(color=COLORS[s], label=s) for s in SENTIMENTS],
              loc="lower right", fontsize=9, framealpha=0.3,
              facecolor=PANEL, edgecolor=BORDER)
for i, (_, row) in enumerate(top20_topics.iterrows()):
    ax_stk.text(101.5, i, f"Score: {row['Score']:+.0f}", va="center", fontsize=8,
                color=COLORS["Positive"] if row["Score"] >= 0 else COLORS["Negative"])

# ── D: Heatmap ──
ax_heat = fig.add_subplot(gs_main[2, 0])
ax_heat.set_facecolor(PANEL)
cat_pct = cat_pivot.div(cat_pivot.sum(axis=1), axis=0) * 100
cmap = LinearSegmentedColormap.from_list("tw", ["#070714","#0f3460","#4f8ef7","#0ec9a8"], N=256)
im = ax_heat.imshow(cat_pct.values, aspect="auto", cmap=cmap, vmin=0, vmax=60)
ax_heat.set_xticks(range(len(SENTIMENTS))); ax_heat.set_xticklabels(SENTIMENTS, fontsize=9.5)
ax_heat.set_yticks(range(len(cat_pct))); ax_heat.set_yticklabels(cat_pct.index, fontsize=9.5)
for i in range(len(cat_pct)):
    for j in range(len(SENTIMENTS)):
        ax_heat.text(j, i, f"{cat_pct.values[i,j]:.0f}%", ha="center", va="center",
                     fontsize=9, color="#fff" if cat_pct.values[i,j] > 20 else MUTED)
for sp in ax_heat.spines.values(): sp.set_edgecolor(BORDER)
cb = plt.colorbar(im, ax=ax_heat, fraction=0.04, pad=0.04)
cb.ax.tick_params(colors=MUTED, labelsize=8); cb.ax.set_ylabel("% share", color=MUTED, fontsize=8)
ax_heat.set_title("Sentiment Heatmap by Category (%)", fontsize=12,
                  fontweight="bold", color=TEXT_COL, pad=12)

# ── E: Net Score ──
ax_score = fig.add_subplot(gs_main[2, 1])
panel(ax_score)
ts_all = ts.sort_values("Score", ascending=True)
bar_colors = [COLORS["Positive"] if v >= 0 else COLORS["Negative"] for v in ts_all["Score"]]
ax_score.barh(range(len(ts_all)), ts_all["Score"].values,
              color=bar_colors, height=0.72, edgecolor=BG, linewidth=0.6)
ax_score.set_yticks(range(len(ts_all)))
ax_score.set_yticklabels(ts_all.index.tolist(), fontsize=7.5)
ax_score.axvline(0, color=BORDER, linewidth=1.2)
ax_score.set_xlabel("Score (PosRate − NegRate)", fontsize=9, labelpad=8)
ax_score.set_title("Net Sentiment Score — All 32 Topics", fontsize=12,
                   fontweight="bold", color=TEXT_COL, pad=12)

# ── F: Keywords ──
ax_kw = fig.add_subplot(gs_main[3, :])
panel(ax_kw)
pos_labels = [w for w, _ in pos_words]; pos_vals = [c for _, c in pos_words]
neg_labels = [w for w, _ in neg_words]; neg_vals = [c for _, c in neg_words]
x_pos = np.arange(len(pos_labels))
x_neg = np.arange(len(neg_labels)) + len(pos_labels) + 2
ax_kw.bar(x_pos, pos_vals, color=COLORS["Positive"], width=0.7, edgecolor=BG, linewidth=0.6, label="Positive")
ax_kw.bar(x_neg, neg_vals, color=COLORS["Negative"], width=0.7, edgecolor=BG, linewidth=0.6, label="Negative")
for x, v, lbl in zip(list(x_pos)+list(x_neg), pos_vals+neg_vals, pos_labels+neg_labels):
    ax_kw.text(x, v+20, lbl, ha="center", va="bottom", fontsize=7.5, rotation=35, color=TEXT_COL)
ax_kw.set_xticks([])
ax_kw.set_ylabel("Word Frequency", fontsize=10, labelpad=8)
ax_kw.set_title("Top Keywords in Positive vs Negative Tweets",
                fontsize=12, fontweight="bold", color=TEXT_COL, pad=14)
ax_kw.legend(fontsize=10, framealpha=0.3, facecolor=PANEL, edgecolor=BORDER)
ax_kw.axvline(len(pos_labels)+0.5, color=BORDER, linewidth=1.5, linestyle="--")
ax_kw.text(len(pos_labels)+1,   max(max(pos_vals),max(neg_vals))*0.9, "Negative →",
           fontsize=8, color=COLORS["Negative"], ha="left")
ax_kw.text(len(pos_labels)-0.5, max(max(pos_vals),max(neg_vals))*0.9, "← Positive",
           fontsize=8, color=COLORS["Positive"], ha="right")

fig.text(0.5, 0.005,
         "Source: Twitter Entity Sentiment Analysis Dataset (Kaggle)  ·  75,682 tweets across 32 topics",
         ha="center", va="bottom", fontsize=8, color=MUTED)

plt.savefig("/mnt/user-data/outputs/sentiment_analysis.png",
            dpi=150, bbox_inches="tight", facecolor=BG)
print("\n✅  Saved → sentiment_analysis.png")
