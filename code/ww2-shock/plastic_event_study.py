# %%
import sys

sys.path.append("..")
from utils import *
from config import *

# %%
df = pd.read_pickle(sears_data_folder / "working" / "sears_products.pkl")
# %%
WW2_MATERIALS_DISRUPTED = [
    "abaca_manila_hemp",
    "mica",
    "quartz",
    "natural_rubber",
    "silk",
    # Chromium / chrome (from chromite)
    "chrome_molybdenum_steel",
    "chrome_vanadium_steel",
    "chromium_steel",
    "chrome_plated_steel",
    "chromium_plating",
    # Manganese
    "manganese_steel",
    # Nickel
    "nickel_silver",
    "nickel_steel",
    "nickel_plated_steel",
    "nickel_plating",
    # Tin
    "tin",
    "tin_plated_steel",
    # Tungsten
    "tungsten_steel",
    "tungsten_carbide",
]
WW2_MATERIALS_DISRUPTED += [
    "zinc",
    "linen_flax",
    "shellac",
    "bamboo",
    "cashmere",
    "hemp",
    "jute",
    "linoleum",
    "kapok",
    "mother_of_pearl",
    "wicker",
]

for material in tqdm(WW2_MATERIALS_DISRUPTED):
    file = (
        data_folder
        / "working"
        / "materials"
        / "specific_materials"
        / f"{material}.parquet"
    )
    if not file.exists():
        print(f"File not found: {file}")
        df[f"has_{material}"] = False
        continue
    material = pd.read_parquet(file)
    df = df.merge(material, on="vid", how="left")

synth = pd.read_parquet(
    data_folder / "working" / "materials" / "generic_materials" / "is_synthetic.parquet"
)
semisynth = pd.read_parquet(
    data_folder
    / "working"
    / "materials"
    / "generic_materials"
    / "is_semisynthetic.parquet"
)

df = df.merge(synth, on="vid", how="left")
df = df.merge(semisynth, on="vid", how="left")
# %%
df["disrupted_by_ww2"] = (
    df[[f"has_{material}" for material in ["natural_rubber", "silk"]]].sum(axis=1) > 0
)

# df["disrupted_by_ww2"] = df["full_description"].str.contains("manila|hemp")
# df["is_synthetic"] = df["is_synthetic"] | (df["full_description"].str.contains("rayon"))
df["is_synthetic2"] = df["is_synthetic"] | df["is_semisynthetic"]

for col in ["is_synthetic", "is_synthetic2", "is_semisynthetic", "disrupted_by_ww2"]:
    df[col] = df[col].astype(int)

# %%
df["nobs"] = 1
pre_war = (
    df[(df.year.between(1930, 1941))]
    .groupby(["unspsc"])
    .agg(
        {
            "disrupted_by_ww2": "mean",
            "is_synthetic": "mean",
            "nobs": "count",
            "log_price": "mean",
        }
    )
    .reset_index()
    .rename(columns={"log_price": "pre_war_log_price"})
)


# %%
event_study_df = (
    df.groupby(["unspsc", "year"])[
        ["is_synthetic", "log_price", "disrupted_by_ww2", "nobs"]
    ]
    .mean()
    .reset_index()
    .rename(columns={"disrupted_by_ww2": "disrupted_material", "nobs": "nobs_year"})
    # .rename(columns={"is_synthetic2": "is_synthetic"})
)
event_study_df = event_study_df.merge(
    pre_war[["unspsc", "disrupted_by_ww2", "nobs", "pre_war_log_price"]],
    on="unspsc",
    how="left",
)
event_study_df = event_study_df.dropna(subset=["disrupted_by_ww2"])
event_study_df["disrupted_by_ww2"] = (event_study_df["disrupted_by_ww2"] > 0.3).astype(
    int
)

# %%
start_year = 1900
end_year = 1990
ref_year = 1930
model = feols(
    f"is_synthetic ~ disrupted_by_ww2 * i(year, ref={ref_year}) | unspsc",
    data=event_study_df[(event_study_df.year.between(start_year, end_year))],
    vcov="hetero",
    # weights="nobs"
    weights="nobs_year",
)

xaxis = []
coef = []
se = []
for year in range(start_year, end_year + 1):
    var = f"disrupted_by_ww2:C(year, contr.treatment(base={ref_year}))[T.{year}]"
    if var in model.coef():
        xaxis.append(year)
        coef.append(model.coef()[var])
        se.append(model.se()[var])
    else:
        xaxis.append(year)
        coef.append(0)
        se.append(0)

plot_df = pd.DataFrame({"year": xaxis, "coef": coef, "se": se})
fig, ax = plt.subplots(figsize=(8, 6))
ax.errorbar(
    plot_df["year"],
    plot_df["coef"],
    yerr=1.96 * plot_df["se"],
    fmt="o",
    capsize=5,
    label="Estimated Effect",
)
ax.axhline(0, color="gray", linestyle="--", linewidth=1)
ax.axvline(1935, color="gray", linestyle="--", linewidth=1)
ax.axvline(1941, color="gray", linestyle="--", linewidth=1)
ax.set_xlabel("")
ax.set_ylabel("Effect")
ax.set_title("Impact of WWII Disruption on Synthetic Material Usage")
ax.legend()

# %%
