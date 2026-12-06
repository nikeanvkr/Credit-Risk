import os
import numpy as np
import pandas as pd
from numpy import linalg
from numpy import random

from collections import Counter
import matplotlib
from matplotlib import pyplot as plt

import seaborn as sns
import scipy
from scipy import stats
from scipy.stats import binom, poisson, norm, t
from numpy.linalg import inv
import statsmodels
from statsmodels.stats.weightstats import ztest

import statsmodels
from statsmodels import stats
from statsmodels.stats import weightstats as ssw
from scipy.stats import f
import statsmodels.api as sm
import statsmodels.stats.multicomp
from statsmodels.formula.api import ols
from statsmodels.stats.multicomp import pairwise_tukeyhsd


from statsmodels.stats import proportion as ssp
from statsmodels.stats.proportion import proportions_ztest
from scipy.stats import chisquare
from statsmodels.stats import rates
from statsmodels.stats.rates import test_poisson
from statsmodels.stats.rates import test_poisson_2indep
from scipy.stats import chi2_contingency


pd.set_option('display.max_columns',None)
eda.size 
eda.describe

edac=eda.copy() #copy of eda df

edac.describe(include='object').T# describe columns with String datatypes

edac.describe(include='number').T # describe columns with String datatypes

for c in edac.select_dtypes(include="object"):
    edac[c] = edac[c].str.strip()
    #to remove spaces from the columns for the datatype string 
    
for c in ["product_category", "sub_category", "payment_mode", "order_status",
          "customer_segment", "device_type", "browser_type", "return_reason"]:
    df[c] = df[c].str.title()


df["payment_mode"] = df["payment_mode"].replace({"Cod": "COD", "Upi": "UPI",
                                                 "Net Banking": "Net Banking"})
                                                 


state_map = {"MAHARASHTRA": "MH", "DELHI": "DL", "KARNATAKA": "KA", "TAMIL NADU": "TN", "GUJARAT": "GJ", "ANDHRA PRADESH": "AP", "UTTAR PRADESH": "UP", "WEST BENGAL": "WB", "HARYANA": "HR", "PUNJAB": "PN","RAJASTHAN": "RJ", "MADHYA PRADESH": "MP"}


for c in ["buyer_state", "seller_state"]:
    s = edac[c].str.upper()
    edac[c] = s.replace(state_map).fillna("Others")
    
edac['return_flag'].unique()

edac['has_reviews'].unique()


edac['loyalty_member'].unique()


yn = {"1": 1, "0": 0, "YES": 1, "NO": 0, "Y": 1, "N": 0, "TRUE": 1, "FALSE": 0}
for c in ["return_flag", "has_reviews", "loyalty_member"]:
    edac[c] = edac[c].astype("string").str.strip().str.upper().map(yn)
    

for c in ["transaction_date", "delivery_date", "return_date"]:
    edac[c] = pd.to_datetime(edac[c], format="mixed", dayfirst=True)


edac['return_date'].unique()
edac['transaction_date'].unique()
edac['delivery_date'].unique()

n0=len(edac)
edac = edac[edac["transaction_id"].isna() | ~edac.duplicated("transaction_id", keep="first")]
log["duplicated_removed"]= n0 - len(edac)
np.unique(edac["transaction_id"].isna())

edac = edac[edac["transaction_date"].notna()]                      

edac = edac[(edac["user_id"].isna()) | (edac["user_id"] > 0)]  
#Remove null user id and user id greater than 0 from df and resubstitute in edac df       

edac["payment_mode"] = edac["payment_mode"].fillna("Unknown")
edac["return_flag"] = edac["return_flag"].fillna(0).astype(int)

bad_disc = (edac["discount_percent"] < 0) | (edac["discount_percent"] > 100)
log["invalid_discount"] = int(bad_disc.sum())
#separate out invalid discount percent in bad_disc df 
edac.loc[bad_disc, "discount_percent"] = np.nan
edac["discount_percent"] = edac["discount_percent"].fillna(
    edac.groupby("product_category")["discount_percent"].transform("median"))
#substitute bad_disc label discount percent with Nan value and then fill nan of discount_percent with discount_percent median for that category


edac["product_price"] = edac["product_price"].fillna(
    edac.groupby("product_category")["product_price"].transform("median"))
    
#Fill Nan value with category median 
edac["price_outlier"] = edac["product_price"] > 100_000
#prices greater than 100000 are entered in new column price_outlier to decide it further

# delivery: remove impossible dates, recalc delivery_days
bad_del = edac["delivery_date"] < edac["transaction_date"]
log["delivery_before_order"] = int(bad_del.sum())
edac.loc[bad_del, ["delivery_date", "delivery_days"]] = np.nan   # keep order, drop bad delivery info
edac["delivery_days"] = (edac["delivery_date"] - edac["transaction_date"]).dt.days

mismatch = (edac["return_flag"] == 0) & (edac["return_reason"].notna() | edac["return_date"].notna())
log["return_mismatch"] = int(mismatch.sum())

edac.loc[edac["return_flag"] == 0, ["return_reason", "return_date"]] = [pd.NA, pd.NaT]
edac.loc[edac["return_date"] < edac["transaction_date"], "return_date"] = pd.NaT
edac["days_to_return"] = (edac["return_date"] - edac["transaction_date"]).dt.days


edac["shipping_flag"] = (edac["shipping_cost"] < 0) | (edac["shipping_cost"] > 500)
edac.loc[edac["shipping_flag"], "shipping_cost"] = np.nan
edac["shipping_cost"] = edac["shipping_cost"].fillna(
    edac.groupby("product_category")["shipping_cost"].transform("median"))

edac["bot_session"] = edac["session_duration_min"] > 600         # flag only
for c in ["seller_rating", "customer_rating"]:
    edac.loc[(edac[c] < 1) | (edac[c] > 5), c] = np.nan
    edac[c] = edac[c].fillna(edac.groupby("product_category")[c].transform("median"))
    
    
gst_rate = {"Books": .05, "Clothing": .12, "Groceries": .05}   # others 18% (assumption)
edac["gst_amount_calc"] = edac["final_price"] * edac["quantity"] * edac["product_category"].map(gst_rate).fillna(.18)
edac["gst_amount"] = edac["gst_amount"].where(edac["gst_amount"] > 0, edac["gst_amount_calc"])

edac["quantity"] = edac["quantity"].clip(lower=1)

# ---- derived columns used later ------------------------------------------
edac["revenue"] = edac["final_price"] * edac["quantity"] * 1.18      # as defined in the problem
edac["year"] = edac["transaction_date"].dt.year
edac["month"] = edac["transaction_date"].dt.month
edac["dow"] = edac["transaction_date"].dt.day_name()
edac["is_weekend"] = edac["transaction_date"].dt.dayofweek >= 5
edac["same_state"] = edac["buyer_state"] == edac["seller_state"]
ON_TIME_DAYS = 7                    # ASSUMPTION: no promised-date column, so <=7 days = on time
edac["on_time"] = np.where(edac["delivery_days"].notna(), edac["delivery_days"] <= ON_TIME_DAYS, np.nan)

log["clean_rows"] = len(edac)
print(pd.Series(log))

# %% 3A. RETURN ANALYSIS
print("Overall return rate:", edac["return_flag"].mean())
print(edac.groupby("product_category")["return_flag"].mean().sort_values(ascending=False))
print(pd.crosstab(edac["product_category"], edac["return_reason"], normalize="index").round(3))
print(edac.groupby("buyer_state")["return_flag"].mean().sort_values(ascending=False))
print(edac.groupby("year")["return_flag"].mean())

edac["seller_band"] = pd.cut(edac["seller_rating"], [0, 2, 3, 4, 5])
print(edac.groupby("seller_band", observed=True)["return_flag"].mean())
print("corr(seller_rating, return_flag):", edac["seller_rating"].corr(edac["return_flag"]))

d = edac["days_to_return"].dropna()
print("Days to return - 80th percentile:", d.quantile(.8), "| % within 30 days:", (d <= 30).mean())

# %% 3B. DELIVERY
print(edac.groupby("buyer_state")["on_time"].mean().sort_values())
print(edac.groupby("product_category")["delivery_days"].mean().sort_values(ascending=False))
print(edac.groupby("same_state")["delivery_days"].mean())
edac["monsoon"] = edac["month"].between(6, 9)
print(edac.groupby("monsoon")[["delivery_days", "on_time"]].mean())
print("corr(delivery_days, customer_rating):", edac["delivery_days"].corr(edac["customer_rating"]))

# %% 3C. PAYMENT MODE
print(edac["payment_mode"].value_counts(normalize=True))
print(pd.crosstab(edac["buyer_state"], edac["payment_mode"], normalize="index").round(3))
print(pd.crosstab(edac["customer_segment"], edac["payment_mode"], normalize="index").round(3))
print(pd.crosstab(edac["device_type"], edac["payment_mode"], normalize="index").round(3))
print(edac.groupby("payment_mode")["return_flag"].mean())

# %% 3D. REGIONAL
state = edac.groupby("buyer_state").agg(revenue=("revenue", "sum"),
                                      orders=("transaction_id", "count"),
                                      customers=("user_id", "nunique"),
                                      aov=("revenue", "mean"),
                                      return_rate=("return_flag", "mean"),
                                      rating=("customer_rating", "mean"),
                                      delivery_days=("delivery_days", "mean"))
state["rev_share_%"] = state["revenue"] / state["revenue"].sum() * 100
print(state.sort_values("revenue", ascending=False))
print("Top-2 state revenue share:", state["rev_share_%"].nlargest(2).sum())

# %% 3E. CATEGORY
COGS_PCT = 0.70   # ASSUMPTION: no cost column, so COGS = 70% of pre-GST sales
edac["sales_pre_gst"] = edac["final_price"] * edac["quantity"]
edac["profit"] = edac["sales_pre_gst"] * (1 - COGS_PCT) - edac["shipping_cost"]
cat = edac.groupby("product_category").agg(revenue=("revenue", "sum"),
                                         profit=("profit", "sum"),
                                         return_rate=("return_flag", "mean"),
                                         rating=("customer_rating", "mean"),
                                         ship_cost=("shipping_cost", "mean"))
cat["margin_%"] = cat["profit"] / (cat["revenue"] / 1.18) * 100
print(cat.sort_values("revenue", ascending=False))
print(edac.pivot_table(index="month", columns="product_category", values="revenue", aggfunc="sum").round(0))

# %% 3F. CUSTOMER SEGMENTS & LTV
print(edac.groupby("customer_segment").agg(aov=("revenue", "mean"), return_rate=("return_flag", "mean")))
user = edac.groupby("user_id").agg(orders=("transaction_id", "count"), clv=("revenue", "sum"))
print(user.describe())
user = user.join(edac.groupby("user_id")[["customer_segment", "loyalty_member"]].first())
print(user.groupby("customer_segment")["clv"].mean())
print(user.groupby("loyalty_member")[["orders", "clv"]].mean())
print(pd.crosstab(edac["customer_segment"], edac["device_type"], normalize="index").round(3))



monthly = edac.groupby(["year", "month"])["revenue"].sum().unstack(0)
print(monthly)
yearly = edac.groupby("year")["revenue"].sum()
print(yearly, yearly.pct_change() * 100)
print(edac.groupby("dow")["revenue"].mean().sort_values())
print(edac.groupby("month")["return_flag"].mean())

# %% 3H. OUTLIERS / ANOMALIES
print("Price > 50K by category:\n", edac[edac["product_price"] > 50_000]["product_category"].value_counts())
print("Delivery > 30 days:", (edac["delivery_days"] > 30).sum())
print("Sessions > 300 min (5h):", (edac["session_duration_min"] > 300).sum(), "| >600:", edac["bot_session"].sum())
print("Zero GST by category:\n", edac[edac["gst_amount"] == 0]["product_category"].value_counts())
print("Negative shipping (flagged):", int(edac["shipping_flag"].sum()))


# %% VISUALS (saved to /visualizations)
import os
os.makedirs("visualizations", exist_ok=True)

def save(name):
    plt.tight_layout(); plt.savefig(f"visualizations/{name}.png", dpi=120); plt.close()

edac.groupby("product_category")["return_flag"].mean().sort_values().plot.barh(title="Return rate by category")
save("return_by_category")
state["rev_share_%"].sort_values().plot.barh(title="Revenue share by state (%)")
save("revenue_by_state")
edac["payment_mode"].value_counts().plot.pie(autopct="%.1f%%", title="Payment mode mix")
save("payment_mix")
monthly.plot(marker="o", title="Monthly revenue by year")
save("monthly_revenue")
sns.heatmap(edac[["product_price", "discount_percent", "quantity", "delivery_days", "seller_rating",
                "customer_rating", "return_flag", "shipping_cost", "session_duration_min"]].corr(),
            annot=True, fmt=".2f", cmap="coolwarm")
save("correlation_heatmap")

# %% 4. RUPEE IMPACT (examples for recommendations)
YEARS = 3
COD_COST, UPI_COST = 75, 5          # ASSUMPTIONS: COD Rs 50-100 (mid), UPI ~Rs 5
cod_orders_per_year = (edac["payment_mode"] == "COD").sum() / YEARS
saving = cod_orders_per_year * 0.20 * (COD_COST - UPI_COST)
print(f"1) Shift 20% COD -> UPI saves ~Rs {saving:,.0f} per year")

# cut return rate of the worst category by 20%
worst = cat["return_rate"].idxmax()
w = edac[(edac["product_category"] == worst) & (edac["return_flag"] == 1)]
print(f"2) Cutting {worst} returns by 20% saves ~Rs {w['revenue'].sum() / YEARS * 0.20:,.0f} per year (refund value)")

# bring low-delivery states up to 90% on-time
print("3) States below 90% on-time:\n", state.join(edac.groupby('buyer_state')['on_time'].mean().rename('on_time'))
      .query("on_time < 0.9")[["on_time", "revenue"]])

# %% 5. EXPORT
keep = [c for c in edac.columns if c not in ["seller_band", "gst_amount_calc"]]
edac[keep].to_csv("ecommerce-transactions-cleaned.csv", index=False)
pd.Series(log).to_csv("cleaning_log.csv", header=["count"])
print("Saved cleaned csv + cleaning log")
