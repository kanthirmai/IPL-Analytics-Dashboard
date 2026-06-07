import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# -----------------------------
# Create output folders
# -----------------------------
os.makedirs("visuals", exist_ok=True)
os.makedirs("cleaned_data", exist_ok=True)

# -----------------------------
# Load Data
# -----------------------------
matches = pd.read_csv("data/matches.csv")
deliveries = pd.read_csv("data/deliveries.csv")

print("=" * 60)
print("IPL DATA ANALYSIS & DATA CLEANING")
print("=" * 60)

# -----------------------------
# Dataset Overview
# -----------------------------
print("\nMatches Shape:", matches.shape)
print("Deliveries Shape:", deliveries.shape)

print("\nMissing Values in Matches")
print(matches.isnull().sum())

print("\nMissing Values in Deliveries")
print(deliveries.isnull().sum())

# -----------------------------
# Remove Duplicates
# -----------------------------
matches.drop_duplicates(inplace=True)
deliveries.drop_duplicates(inplace=True)

# -----------------------------
# Standardize Team Names
# -----------------------------
team_mapping = {
    'Delhi Daredevils': 'Delhi Capitals',
    'Kings XI Punjab': 'Punjab Kings'
}

matches.replace(team_mapping, inplace=True)
deliveries.replace(team_mapping, inplace=True)

# -----------------------------
# Save Cleaned Files
# -----------------------------
matches.to_csv("cleaned_data/matches_cleaned.csv", index=False)
deliveries.to_csv("cleaned_data/deliveries_cleaned.csv", index=False)

print("\nCleaned datasets saved.")

# ======================================================
# ANALYSIS 1 : TOP TEAMS
# ======================================================

top_teams = matches['winner'].value_counts().head(10)

plt.figure(figsize=(10,5))
sns.barplot(x=top_teams.index, y=top_teams.values)
plt.title("Top 10 Most Successful IPL Teams")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("visuals/top_teams.png")
plt.close()

# ======================================================
# ANALYSIS 2 : TOSS IMPACT
# ======================================================

matches["toss_match_win"] = (
    matches["toss_winner"] == matches["winner"]
)

toss_win_percentage = (
    matches["toss_match_win"].mean() * 100
)

print(f"\nToss Winner Also Won Match: {toss_win_percentage:.2f}%")

# ======================================================
# ANALYSIS 3 : TEAM PERFORMANCE
# ======================================================

matches_played = pd.concat([
    matches["team1"],
    matches["team2"]
]).value_counts()

wins = matches["winner"].value_counts()

team_performance = pd.DataFrame({
    "Matches": matches_played,
    "Wins": wins
}).fillna(0)

team_performance["Win_Percentage"] = (
    team_performance["Wins"] /
    team_performance["Matches"] * 100
)

team_performance.reset_index(inplace=True)
team_performance.rename(
    columns={"index": "Team"},
    inplace=True
)

team_performance.to_csv(
    "cleaned_data/team_performance.csv",
    index=False
)

# ======================================================
# ANALYSIS 4 : TOP BATSMEN
# ======================================================

batter_stats = deliveries.groupby(
    "batter"
).agg(
    Runs=("batsman_runs", "sum"),
    Balls=("ball", "count")
).reset_index()

batter_stats["StrikeRate"] = (
    batter_stats["Runs"] /
    batter_stats["Balls"] * 100
)

batter_stats = batter_stats.sort_values(
    "Runs",
    ascending=False
)

batter_stats.to_csv(
    "cleaned_data/batter_stats.csv",
    index=False
)

top_batsmen = batter_stats.head(10)

plt.figure(figsize=(10,5))
sns.barplot(
    x=top_batsmen["Runs"],
    y=top_batsmen["batter"]
)
plt.title("Top 10 IPL Run Scorers")
plt.tight_layout()
plt.savefig("visuals/top_batsmen.png")
plt.close()

# ======================================================
# ANALYSIS 5 : TOP BOWLERS
# ======================================================

bowler_stats = deliveries.groupby(
    "bowler"
)["is_wicket"].sum().reset_index()

bowler_stats.rename(
    columns={"is_wicket": "Wickets"},
    inplace=True
)

bowler_stats = bowler_stats.sort_values(
    "Wickets",
    ascending=False
)

bowler_stats.to_csv(
    "cleaned_data/bowler_stats.csv",
    index=False
)

top_bowlers = bowler_stats.head(10)

plt.figure(figsize=(10,5))
sns.barplot(
    x=top_bowlers["Wickets"],
    y=top_bowlers["bowler"]
)
plt.title("Top 10 IPL Wicket Takers")
plt.tight_layout()
plt.savefig("visuals/top_bowlers.png")
plt.close()

# ======================================================
# ANALYSIS 6 : PLAYER OF MATCH
# ======================================================

pom = matches["player_of_match"].value_counts()

pom_df = pom.reset_index()
pom_df.columns = ["Player", "Awards"]

pom_df.to_csv(
    "cleaned_data/player_of_match_stats.csv",
    index=False
)

# ======================================================
# ANALYSIS 7 : VENUE ANALYSIS
# ======================================================

venue_stats = matches.groupby(
    "venue"
).size().reset_index(name="Matches")

venue_stats.to_csv(
    "cleaned_data/venue_stats.csv",
    index=False
)

# ======================================================
# ANALYSIS 8 : HIGHEST TEAM SCORES
# ======================================================

team_scores = deliveries.groupby(
    ["match_id", "batting_team"]
)["total_runs"].sum().reset_index()

highest_scores = team_scores.sort_values(
    "total_runs",
    ascending=False
)

highest_scores.to_csv(
    "cleaned_data/highest_team_scores.csv",
    index=False
)

# ======================================================
# ANALYSIS 9 : ORANGE CAP
# ======================================================

orange_cap = deliveries.groupby(
    "batter"
)["batsman_runs"].sum().reset_index()

orange_cap = orange_cap.sort_values(
    "batsman_runs",
    ascending=False
)

orange_cap.to_csv(
    "cleaned_data/orange_cap_stats.csv",
    index=False
)

# ======================================================
# ANALYSIS 10 : PURPLE CAP
# ======================================================

purple_cap = deliveries.groupby(
    "bowler"
)["is_wicket"].sum().reset_index()

purple_cap = purple_cap.sort_values(
    "is_wicket",
    ascending=False
)

purple_cap.to_csv(
    "cleaned_data/purple_cap_stats.csv",
    index=False
)

plt.figure(figsize=(10,5))
top_win = team_performance.sort_values(
    "Win_Percentage",
    ascending=False
).head(10)

sns.barplot(
    x=top_win["Win_Percentage"],
    y=top_win["Team"]
)

plt.title("Top Teams by Win Percentage")
plt.tight_layout()
plt.savefig("visuals/team_win_percentage.png")
plt.show()
top_runs = orange_cap.head(10)

plt.figure(figsize=(10,5))
sns.barplot(
    x=top_runs["batsman_runs"],
    y=top_runs["batter"]
)

plt.title("Orange Cap Leaders")
plt.tight_layout()
plt.savefig("visuals/orange_cap.png")
plt.show()
top_wickets = purple_cap.head(10)

plt.figure(figsize=(10,5))
sns.barplot(
    x=top_wickets["is_wicket"],
    y=top_wickets["bowler"]
)

plt.title("Purple Cap Leaders")
plt.tight_layout()
plt.savefig("visuals/purple_cap.png")
plt.show()
top_venues = venue_stats.sort_values(
    "Matches",
    ascending=False
).head(10)

plt.figure(figsize=(10,5))
sns.barplot(
    x=top_venues["Matches"],
    y=top_venues["venue"]
)

plt.title("Most Used IPL Venues")
plt.tight_layout()
plt.savefig("visuals/top_venues.png")
plt.show()