
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


# Chart 1: Average resolution time by city
def chart_city_bar(tickets):
    closed = tickets[tickets["resolution_hours"].notna()]

    closed = closed[closed["city"].isin(
        ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]
    )]

    city_means = (
        closed.groupby("city")["resolution_hours"]
        .mean()
        .sort_values()
    )

    fig, ax = plt.subplots()

    ax.bar(city_means.index, city_means.values)

    ax.set_title("1. Average Resolution Time by City (Hours)")
    ax.set_xlabel("City")
    ax.set_ylabel("Average Resolution Time (Hours)")

    plt.xticks(rotation=45)
    fig.tight_layout()

    return fig


# Chart 2: Distribution of resolution hours
def chart_resolution_hist(tickets):
    closed = tickets[tickets["resolution_hours"].notna()]

    fig, ax = plt.subplots()

    ax.hist(closed["resolution_hours"], bins=20)

    ax.set_title("2. Distribution of Ticket Resolution Times (Hours)")
    ax.set_xlabel("Resolution Time (Hours)")
    ax.set_ylabel("Number of Tickets")

    fig.tight_layout()

    return fig


# Chart 3: Correlation heatmap
def chart_corr_heatmap(features):
    numeric_features = features.select_dtypes(include="number")
    correlation = numeric_features.corr()

    fig, ax = plt.subplots()

    image = ax.imshow(correlation, cmap="coolwarm", vmin=-1, vmax=1)

    ax.set_xticks(range(len(correlation.columns)))
    ax.set_yticks(range(len(correlation.columns)))

    ax.set_xticklabels(correlation.columns, rotation=45, ha="right")
    ax.set_yticklabels(correlation.columns)

    ax.set_title("3. Subscriber Feature Correlation Heatmap")

    fig.colorbar(image, ax=ax)

    fig.tight_layout()

    return fig
