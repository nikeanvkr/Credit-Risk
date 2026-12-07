"""
Builds ONE PDF: Data Cleaning Report + Exploratory Data Analysis Report.

Run AFTER capstone_eda_solution.py (it creates the cleaned csv and cleaning log).
Needed in the same folder:
    ecommerce-transactions-raw.csv
    ecommerce-transactions-cleaned.csv
    cleaning_log.csv
Run:  python generate_report.py     ->  EDA_Capstone_Report.pdf
Every number and insight sentence is computed from your data, nothing is typed in by hand.
"""
import os
from xml.sax.saxutils import escape as E

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.lib.utils import ImageReader
from reportlab.platypus import (Image, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

RAW, CLEAN, LOG = ("ecommerce-transactions-raw.csv", "ecommerce-transactions-cleaned.csv",
                   "cleaning_log.csv")
OUT = "EDA_Capstone_Report.pdf"
VIS = "visualizations"
os.makedirs(VIS, exist_ok=True)
sns.set_style("whitegrid")

# ---------------------------------------------------------------- load
raw = pd.read_csv(RAW)
df = pd.read_csv(CLEAN, parse_dates=["transaction_date", "delivery_date", "return_date"])
log = pd.read_csv(LOG, index_col=0)["count"].to_dict()

pct = lambda x: f"{x * 100:.1f}%"
inr = lambda x: f"Rs {x:,.0f}"            # "Rs" because the built-in PDF font has no rupee glyph
YEARS = max((df["transaction_date"].max() - df["transaction_date"].min()).days / 365.25, 1)

# ---------------------------------------------------------------- styles / helpers
ss = getSampleStyleSheet()
H1 = ParagraphStyle("H1", parent=ss["Heading1"], textColor=colors.HexColor("#1F3A5F"), spaceAfter=8)
H2 = ParagraphStyle("H2", parent=ss["Heading2"], keepWithNext=1, textColor=colors.HexColor("#2E5C8A"), spaceBefore=10, spaceAfter=4)
BODY = ParagraphStyle("B", parent=ss["Normal"], fontSize=9.5, leading=13)
BUL = ParagraphStyle("BUL", parent=BODY, leftIndent=12, bulletIndent=2, spaceAfter=2)
SMALL = ParagraphStyle("S", parent=BODY, fontSize=8, textColor=colors.grey)
story = []


def p(t, style=BODY):
    story.append(Paragraph(t, style))


def bullets(items):
    for t in items:
        if not t:
            continue
        story.append(Paragraph(t, BUL, bulletText="\u2022"))


def table(rows, widths=None):
    t = Table(rows, colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1F3A5F")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#EEF3F8")]),
        ("GRID", (0, 0), (-1, -1), 0.25, colors.lightgrey),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    story.append(t)
    story.append(Spacer(1, 6))


def chart(fig_name, width=15.5 * cm):
    path = f"{VIS}/{fig_name}.png"
    plt.tight_layout()
    plt.savefig(path, dpi=130)
    plt.close()
    w, h = ImageReader(path).getSize()
    story.append(Image(path, width=width, height=width * h / w))
    story.append(Spacer(1, 6))


# ================================================================ KPIs
n_orders = len(df)
revenue = df["revenue"].sum()
kpi = {
    "Orders": f"{n_orders:,}", "Unique customers": f"{df['user_id'].nunique():,}",
    "Total revenue (incl. GST)": inr(revenue), "Average order value": inr(df["revenue"].mean()),
    "Return rate": pct(df["return_flag"].mean()),
    "Avg delivery days": f"{df['delivery_days'].mean():.1f}",
    "On-time delivery (<=7 days)": pct(df["on_time"].mean()),
    "Avg customer rating": f"{df['customer_rating'].mean():.2f}",
}

# ================================================================ TITLE
p("E-Commerce Transactions", ParagraphStyle("T", parent=ss["Title"], fontSize=24, spaceBefore=120))
p("Data Cleaning Report and Exploratory Data Analysis", ParagraphStyle("T2", parent=ss["Title"], fontSize=15))
p(f"Dataset: {len(raw):,} raw transactions, {raw.shape[1]} columns | "
  f"Period: {df['transaction_date'].min():%d %b %Y} to {df['transaction_date'].max():%d %b %Y}",
  ParagraphStyle("c", parent=BODY, alignment=1, spaceBefore=20))
story.append(PageBreak())

# ================================================================ EXEC SUMMARY
p("Executive Summary", H1)
table([["Metric", "Value"]] + [[k, v] for k, v in kpi.items()], [8 * cm, 6 * cm])

cat = df.groupby("product_category").agg(revenue=("revenue", "sum"), profit=("profit", "sum"),
                                         ret=("return_flag", "mean"), rating=("customer_rating", "mean"))
cat["margin"] = cat["profit"] / (cat["revenue"] / 1.18)
state = df.groupby("buyer_state").agg(revenue=("revenue", "sum"), orders=("revenue", "size"),
                                      ret=("return_flag", "mean"), on_time=("on_time", "mean"),
                                      rating=("customer_rating", "mean"), dd=("delivery_days", "mean"))
state["share"] = state["revenue"] / state["revenue"].sum()
pay = df["payment_mode"].value_counts(normalize=True)
top2 = state["share"].nlargest(2)
yearly = df.groupby("year")["revenue"].sum()

p("Key findings", H2)
bullets([
    f"Top two states ({E(', '.join(top2.index))}) generate {pct(top2.sum())} of revenue.",
    f"<b>{E(cat['revenue'].idxmax())}</b> is the largest category ({pct(cat['revenue'].max() / revenue)} of revenue); "
    f"<b>{E(cat['ret'].idxmax())}</b> has the highest return rate ({pct(cat['ret'].max())}).",
    f"<b>{E(pay.index[0])}</b> is the most used payment mode ({pct(pay.iloc[0])})."
    + (f" COD makes up {pct(pay['COD'])} of orders." if "COD" in pay.index else ""),
    f"Overall return rate is {pct(df['return_flag'].mean())}; on-time delivery is {pct(df['on_time'].mean())}.",
    (f"Revenue moved from {inr(yearly.iloc[0])} in {yearly.index[0]} to {inr(yearly.iloc[-1])} in {yearly.index[-1]}."
     if len(yearly) > 1 else ""),
])
story.append(PageBreak())

# ================================================================ PART 1: CLEANING
p("Part 1: Data Cleaning Report", H1)
p("1.1 Overview", H2)
table([["", "Rows"],
       ["Raw dataset", f"{log.get('raw_rows', len(raw)):,.0f}"],
       ["Rows removed (duplicates, bad dates, negative user ids)", f"{log.get('raw_rows', len(raw)) - log.get('clean_rows', len(df)):,.0f}"],
       ["Clean dataset", f"{log.get('clean_rows', len(df)):,.0f}"]], [11 * cm, 4 * cm])

p("1.2 Issues found and fixed", H2)
labels = {"duplicates_removed": ("Duplicate transaction_id rows", "Kept first occurrence, removed the rest"),
          "invalid_discount": ("Discount below 0 or above 100", "Set to missing, filled with category median"),
          "final_price_fixed": ("final_price not equal to price x (1 - discount)", "Recalculated from price and discount"),
          "delivery_before_order": ("Delivery date before order date", "Delivery info cleared, order kept"),
          "return_mismatch": ("Return reason/date present but return_flag = 0", "Reason and date cleared")}
rows = [["Issue", "Rows affected", "Treatment"]]
for k, (a, b) in labels.items():
    if k in log:
        rows.append([a, f"{log[k]:,.0f}", b])
rows.append(["Shipping cost negative or above Rs 500", f"{int(df['shipping_flag'].sum()):,}", "Set to missing, filled with category median"])
rows.append(["Sessions longer than 10 hours", f"{int(df['bot_session'].sum()):,}", "Flagged as possible bots, kept"])
rows.append(["Product price above Rs 100,000", f"{int(df['price_outlier'].sum()):,}", "Flagged, kept"])
rows.append(["GST amount equal to 0", f"{int(df['gst_zero_flag'].sum()):,}", "Recalculated from category GST rate"])
table(rows, [6.5 * cm, 2.5 * cm, 7 * cm])

p("1.3 Missing values before and after", H2)
nb, na = raw.isna().sum(), df.isna().sum()
mv = pd.DataFrame({"before": nb, "after": na.reindex(nb.index)}).query("before > 0 or after > 0")
mv = mv.sort_values("before", ascending=False).head(14)
table([["Column", "Missing before", "Missing after"]] + [[i, int(r.before), int(r.after)] for i, r in mv.iterrows()],
      [6 * cm, 4 * cm, 4 * cm])
p("Remaining missing values in return_reason, return_date and delivery fields are expected: "
  "they are empty for orders that were not returned or not delivered.", SMALL)

p("1.4 Standardisation steps", H2)
bullets(["Text columns trimmed and given consistent case (payment mode acronyms such as COD and UPI restored).",
         "State names converted to 2-letter codes; missing states labelled OTHERS.",
         "Yes/No style columns converted to 1/0.",
         "Mixed date formats parsed with day-first rule; unreadable dates removed.",
         "Missing payment mode labelled Unknown rather than guessed.",
         "Missing prices and ratings filled with the median of the same product category."])
p("Assumptions: GST rate 5% for Books and Groceries, 12% for Clothing, 18% otherwise. "
  "On-time delivery means delivered within 7 days (no promised-date column exists). "
  "Cost of goods is assumed to be 70% of pre-GST sales for margin estimates.", SMALL)
story.append(PageBreak())

# ================================================================ PART 2: EDA
p("Part 2: Exploratory Data Analysis", H1)

# ---- A returns
p("2.1 Returns", H2)
ret_cat = df.groupby("product_category")["return_flag"].mean().sort_values()
fig, ax = plt.subplots(figsize=(7, 3.2))
ret_cat.plot.barh(ax=ax, color="#2E5C8A")
ax.axvline(df["return_flag"].mean(), color="red", ls="--", label="overall")
ax.set_title("Return rate by category"); ax.legend()
chart("return_by_category")
reasons = df["return_reason"].value_counts(normalize=True)
rd = df["days_to_return"].dropna()
corr_sr = df["seller_rating"].corr(df["return_flag"])
ret_state = df.groupby("buyer_state")["return_flag"].mean()
bullets([
    f"Highest return rate: <b>{E(ret_cat.index[-1])}</b> ({pct(ret_cat.iloc[-1])}); lowest: {E(ret_cat.index[0])} ({pct(ret_cat.iloc[0])}).",
    f"Most common return reason: <b>{E(reasons.index[0])}</b> ({pct(reasons.iloc[0])} of returns)." if len(reasons) else "",
    f"State with highest return rate: {E(ret_state.idxmax())} ({pct(ret_state.max())}).",
    f"Seller rating vs returns correlation is {corr_sr:.2f} "
    f"({'higher rated sellers have fewer returns' if corr_sr < -0.05 else 'little relationship'}).",
    f"80% of returns happen within {rd.quantile(.8):.0f} days; {pct((rd <= 30).mean())} fall inside a 30-day window." if len(rd) else "",
])

# ---- B delivery
p("2.2 Delivery performance", H2)
ot = state["on_time"].sort_values()
fig, ax = plt.subplots(figsize=(7, 3.6))
ot.plot.barh(ax=ax, color="#3B8E6B")
ax.axvline(0.9, color="red", ls="--", label="90% target")
ax.set_title("On-time delivery by buyer state"); ax.legend()
chart("ontime_by_state")
ss_dd = df.groupby("same_state")["delivery_days"].mean()
mon = df.assign(monsoon=df["month"].between(6, 9)).groupby("monsoon")["delivery_days"].mean()
d_corr = df["delivery_days"].corr(df["customer_rating"])
bullets([
    f"Slowest state on time delivery: <b>{E(ot.index[0])}</b> ({pct(ot.iloc[0])}); best: {E(ot.index[-1])} ({pct(ot.iloc[-1])}).",
    f"Same-state orders take {ss_dd.get(True, np.nan):.1f} days vs {ss_dd.get(False, np.nan):.1f} days cross-state.",
    f"Monsoon months (Jun-Sep) average {mon.get(True, np.nan):.1f} days vs {mon.get(False, np.nan):.1f} otherwise.",
    f"Delivery days vs customer rating correlation: {d_corr:.2f}.",
])

# ---- C payment
p("2.3 Payment behaviour", H2)
fig, ax = plt.subplots(figsize=(5.2, 3.6))
pay.plot.pie(ax=ax, autopct="%.1f%%", ylabel="", colors=sns.color_palette("Set2"))
ax.set_title("Payment mode mix")
chart("payment_mix", 11 * cm)
pr = df.groupby("payment_mode")["return_flag"].mean().sort_values(ascending=False)
bullets([
    f"<b>{E(pay.index[0])}</b> leads with {pct(pay.iloc[0])} of orders.",
    f"Highest return rate by payment mode: {E(pr.index[0])} ({pct(pr.iloc[0])}); lowest: {E(pr.index[-1])} ({pct(pr.iloc[-1])}).",
])
if "COD" in pay.index:
    cod_state = pd.crosstab(df["buyer_state"], df["payment_mode"], normalize="index")["COD"].sort_values(ascending=False)
    bullets([f"COD share is highest in {E(cod_state.index[0])} ({pct(cod_state.iloc[0])}) and lowest in {E(cod_state.index[-1])} ({pct(cod_state.iloc[-1])})."])

# ---- D regional
p("2.4 Regional revenue", H2)
fig, ax = plt.subplots(figsize=(7, 3.6))
(state["share"].sort_values() * 100).plot.barh(ax=ax, color="#C8793C")
ax.set_title("Revenue share by buyer state (%)")
chart("revenue_by_state")
top = state.sort_values("revenue", ascending=False).head(6)
table([["State", "Revenue", "Share", "Orders", "Return rate", "Avg rating"]] +
      [[i, inr(r.revenue), pct(r.share), f"{r.orders:,.0f}", pct(r.ret), f"{r.rating:.2f}"] for i, r in top.iterrows()],
      [2.5 * cm, 4 * cm, 2 * cm, 2 * cm, 2.5 * cm, 2.5 * cm])

# ---- E category
p("2.5 Product categories", H2)
fig, axs = plt.subplots(1, 2, figsize=(9, 3.2))
cat["revenue"].sort_values().plot.barh(ax=axs[0], color="#2E5C8A"); axs[0].set_title("Revenue")
(cat["margin"].sort_values() * 100).plot.barh(ax=axs[1], color="#3B8E6B"); axs[1].set_title("Estimated margin (%)")
chart("category_revenue_margin")
pm = df.pivot_table(index="month", columns="product_category", values="revenue", aggfunc="sum")
peak = pm.idxmax()
bullets([
    f"Highest margin: <b>{E(cat['margin'].idxmax())}</b> ({pct(cat['margin'].max())}); lowest: {E(cat['margin'].idxmin())} ({pct(cat['margin'].min())}).",
    f"Best rated category: {E(cat['rating'].idxmax())} ({cat['rating'].max():.2f}); worst: {E(cat['rating'].idxmin())} ({cat['rating'].min():.2f}).",
    "Peak revenue month by category: " + "; ".join(f"{E(c)} month {int(m)}" for c, m in peak.items()) + ".",
])

# ---- F customers
p("2.6 Customers and segments", H2)
user = df.dropna(subset=["user_id"]).groupby("user_id").agg(orders=("revenue", "size"), clv=("revenue", "sum"),
                                                            seg=("customer_segment", "first"),
                                                            loyal=("loyalty_member", "first"))
seg = df.groupby("customer_segment").agg(aov=("revenue", "mean"), ret=("return_flag", "mean"))
seg["clv"] = user.groupby("seg")["clv"].mean()
fig, ax = plt.subplots(figsize=(6, 3))
seg["clv"].sort_values().plot.barh(ax=ax, color="#7A5C9E")
ax.set_title("Average customer lifetime value by segment")
chart("clv_by_segment", 12 * cm)
table([["Segment", "Avg order value", "Return rate", "Avg lifetime value"]] +
      [[i, inr(r.aov), pct(r.ret), inr(r.clv)] for i, r in seg.iterrows()], [4 * cm, 4 * cm, 3 * cm, 4 * cm])
lo = user.groupby("loyal")[["orders", "clv"]].mean()
bullets([
    f"{pct((user['orders'] > 1).mean())} of customers ordered more than once; median customer lifetime value is {inr(user['clv'].median())}.",
    (f"Loyalty members place {lo.loc[1, 'orders']:.1f} orders on average vs {lo.loc[0, 'orders']:.1f} for non-members."
     if {0, 1} <= set(lo.index) else ""),
    f"Highest value segment: {E(seg['clv'].idxmax())} ({inr(seg['clv'].max())} per customer).",
])

# ---- G time
p("2.7 Time trends", H2)
monthly = df.groupby(["year", "month"])["revenue"].sum().unstack(0)
fig, ax = plt.subplots(figsize=(7.5, 3.3))
monthly.plot(ax=ax, marker="o"); ax.set_title("Monthly revenue by year"); ax.set_xlabel("Month")
chart("monthly_revenue")
dow = df.groupby("dow")["revenue"].mean().sort_values()
we = df.groupby("is_weekend")["revenue"].mean()
yoy = yearly.pct_change().dropna() * 100
bullets([
    f"Best month overall: month {int(monthly.mean(axis=1).idxmax())}; weakest: month {int(monthly.mean(axis=1).idxmin())}.",
    ("Year-on-year growth: " + ", ".join(f"{int(y)}: {v:+.1f}%" for y, v in yoy.items()) + ".") if len(yoy) else "",
    f"Best day of week for average order value: {E(dow.index[-1])}; weakest: {E(dow.index[0])}.",
    f"Weekend orders average {inr(we.get(True, np.nan))} vs {inr(we.get(False, np.nan))} on weekdays.",
])
p("Note: a partial first or last year can distort growth figures.", SMALL)

# ---- relationships + anomalies
p("2.8 Relationships between variables", H2)
cols = ["product_price", "discount_percent", "quantity", "delivery_days", "seller_rating",
        "customer_rating", "return_flag", "shipping_cost", "session_duration_min"]
fig, ax = plt.subplots(figsize=(7, 5))
sns.heatmap(df[cols].corr(), annot=True, fmt=".2f", cmap="coolwarm", ax=ax, annot_kws={"size": 7})
ax.set_title("Correlation heatmap")
chart("correlation_heatmap", 13 * cm)
cm_ = df[cols].corr().where(~np.eye(len(cols), dtype=bool)).abs().stack().sort_values(ascending=False)
a, b = cm_.index[0]
p(f"Strongest relationship: <b>{a}</b> and <b>{b}</b> (|r| = {cm_.iloc[0]:.2f}).")

p("2.9 Anomalies and outliers", H2)
table([["Check", "Count"],
       ["Product price above Rs 50,000", f"{int((df['product_price'] > 50000).sum()):,}"],
       ["Delivery longer than 30 days", f"{int((df['delivery_days'] > 30).sum()):,}"],
       ["Session longer than 5 hours", f"{int((df['session_duration_min'] > 300).sum()):,}"],
       ["Session longer than 10 hours (possible bot)", f"{int(df['bot_session'].sum()):,}"],
       ["Zero GST amount (original data)", f"{int(df['gst_zero_flag'].sum()):,}"],
       ["Invalid shipping cost", f"{int(df['shipping_flag'].sum()):,}"]], [10 * cm, 4 * cm])
story.append(PageBreak())

# ================================================================ RECOMMENDATIONS
p("Part 3: Recommendations with estimated impact", H1)
COD_COST, UPI_COST = 75, 5
n_cod = (df["payment_mode"] == "COD").sum() / YEARS
save_cod = n_cod * 0.20 * (COD_COST - UPI_COST)
worst = cat["ret"].idxmax()
w_val = df[(df["product_category"] == worst) & (df["return_flag"] == 1)]["revenue"].sum() / YEARS
low = state[state["on_time"] < 0.9].sort_values("on_time")
bullets([
    f"<b>1. Move 20% of COD orders to prepaid/UPI.</b> About {n_cod:,.0f} COD orders per year at an assumed handling "
    f"cost difference of Rs {COD_COST - UPI_COST} per order saves roughly <b>{inr(save_cod)} per year</b>.",
    f"<b>2. Reduce returns in {E(worst)} by 20%.</b> Returned revenue in this category is about {inr(w_val)} per year, "
    f"so a 20% cut protects roughly <b>{inr(w_val * 0.2)} per year</b>. Start with the top return reason "
    f"({E(reasons.index[0]) if len(reasons) else 'n/a'}).",
    (f"<b>3. Fix delivery in states below 90% on time</b> ({E(', '.join(low.index[:5]))}). "
     f"These states carry {inr(low['revenue'].sum())} of revenue, which is exposed to churn from late deliveries.")
    if len(low) else "<b>3. Delivery:</b> every state meets the 90% on-time target; focus on keeping it there.",
])
p("Estimates use the assumptions listed in section 1.4 and should be re-checked with real cost figures.", SMALL)


# ================================================================ build
def footer(canvas, doc):
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.grey)
    canvas.drawCentredString(A4[0] / 2, 1.2 * cm, f"Page {doc.page}")


SimpleDocTemplate(OUT, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                  topMargin=2 * cm, bottomMargin=2 * cm,
                  title="E-Commerce EDA Report").build(story, onFirstPage=footer, onLaterPages=footer)
print("Saved", OUT)
