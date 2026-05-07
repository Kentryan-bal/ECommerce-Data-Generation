# E-Commerce Promotion Intelligence & Synthetic Structural Modeling

An end-to-end synthetic data pipeline for generating and rigorously cleaning high-fidelity e-commerce customer, campaign, and purchase data to analyze promotional effectiveness, redemption bias, and revenue cannibalization in the Philippine market.

---

## 📄 Executive Summary

This project creates a **controlled ground-truth environment** for testing promotional campaign effectiveness. Using a two-stage pipeline:

1. **Data Generation** (`0_E-Commerce_Dataset_Generator.ipynb`) — Synthesizes 10,000 customers, 18 campaigns, and ~1.5M purchase transactions with realistic behavior patterns
2. **Data Cleaning** (`1_E-Commerce_Cleaned.ipynb`) — Validates, standardizes, and enriches raw data with analytical views

The final output provides analysis-ready datasets for evaluating campaign ROI, redemption rates, and revenue impact across customer segments—with known ground truth for testing analytical methods.

---

## 🎯 Problem & Context

### Business Landscape
The Philippine e-commerce ecosystem (Shopee, Lazada, etc.) relies heavily on discount vouchers to drive GMV (Gross Merchandise Volume). However, traditional reporting suffers from **selection bias**:
- High-value customers receive more coupons (targeting) → appear to benefit most from promotions
- But they would have purchased anyway (cannibalization)
- Naive comparison of promotional vs. organic orders overstates true uplift

### The Solution
This project builds a **controlled environment** where:
- **Ground truth is known:** All data generation rules are explicit
- **Treatment assignment is documented:** Mass campaigns are random; targeted campaigns favor high-value customers
- **Outcomes are traceable:** Every purchase, redemption, and revenue figure can be traced back to its source
- **Analytical traps are intentional:** Tests model robustness against selection bias

This enables rigorous evaluation of how well different analytical approaches identify true campaign effectiveness.

---

## 🛠 Tech Stack

| Component | Technology |
|-----------|-----------|
| **Language** | Python 3.x |
| **Data Manipulation** | Pandas, NumPy |
| **Statistical Modeling** | SciPy (distributions & random sampling) |
| **Environment** | Jupyter Notebooks (.ipynb) |
| **Data Storage** | CSV files |
| **Domain Context** | Philippine E-commerce (commission-based revenue model) |

---

## 📂 Notebooks & Process Workflow

### Notebook 1: `0_E-Commerce_Dataset_Generator.ipynb` — The "Engine"

Generates 10,000 customer records with realistic e-commerce behavior patterns using statistical distributions.

**What it creates:**

1. **Latent Trait Model**: Each customer gets three hidden behavioral traits (propensity to buy, price sensitivity, loyalty) drawn from a correlated multivariate normal distribution
2. **Customer Profiles**: Demographics (age, gender, region, device), signup dates, and historical purchase behavior
3. **Customer Segments**: Customers partitioned into 4 groups (At-Risk, Occasional, Frequent, VIP) based on historical spending and order frequency
4. **Campaign Setup**: Creates 18 promotional campaigns (12 monthly mass campaigns, 6 targeted campaigns) spanning the full year with varying discount levels
5. **Offer Assignment**: Simulates which customers receive which offers:
   - Mass campaigns: ~70% random reach
   - Targeted campaigns: Higher probability for high-value and purchase-prone customers (selection bias)
6. **Daily Purchase Simulation**: Generates ~1.5M individual purchase orders across the year, incorporating:
   - Seasonal patterns (stronger demand mid-year)
   - Payday effects (15th/30th of month spikes)
   - Weekend shopping patterns
7. **Offer Redemption**: For purchases made during active campaigns, simulates whether customers actually use the coupon (8–15% overall redemption rate)
8. **Revenue Calculation**: Computes gross amount, discount value, and net revenue for each transaction

**Output (`raw/` folder):**
- `customers.csv` (590 KB) — customer profiles without latent traits
- `offers.csv` (1 KB) — campaign definitions
- `purchases.csv` (2.7 MB) — all orders with amounts
- `redemptions.csv` (5.4 MB) — customer-offer interactions and redemption tracking
- `segments.csv` (147 bytes) — segment summaries

---

### Notebook 2: `1_E-Commerce_Cleaned.ipynb` — The "Refinery"

Validates, cleans, and constructs analysis-ready views from the raw synthetic data.

**What it does:**

1. **Data Inspection**: Examines shape, data types, null counts, and duplicates across all 5 tables to establish a quality baseline

2. **Table-by-Table Cleaning**:
   - **Customers**: Parses dates, enforces age range (18–80), validates segments, checks referential integrity
   - **Offers**: Validates discount percentages, date ranges, and campaign types
   - **Purchases**: Parses dates, casts offer IDs to nullable integers, rounds monetary values, verifies `net_amount = gross_amount - discount_amount`
   - **Redemptions**: Deduplicates (customer_id, offer_id) pairs, ensures `redeem_date` only exists when redeemed, validates referential integrity
   - **Segments**: Recalculates segment summaries (`size`, `avg_hist_spend`) from cleaned customer table to ensure consistency

3. **Constructs 3 Analysis-Ready Views**:

   **View 1: `view_offer_redemption`** — One row per customer-offer assignment
   - Columns: customer segment, offer details, send & redemption flags, dates
   - Use case: Analyze redemption rates by segment and campaign type

   **View 2: `view_purchase_detail`** — One row per purchase order
   - Columns: customer segment, order amounts (gross/discount/net), promotion type, discount percentage
   - Use case: Revenue analysis, AOV by segment, cannibalization assessment

   **View 3: `view_campaign_summary`** — One row per offer
   - Columns: campaign type, discount %, send count, redemptions, redemption rate, total revenue, discount cost, revenue per send
   - Use case: Campaign ROI analysis and performance benchmarking

**Output (`cleaned/` folder):**
- 5 validated base tables (same names as raw)
- 3 analysis-ready views (view_*.csv files)

---

## 📊 Data Schema & Relationships

### Entity-Relationship Overview

```
customers
├── customer_id (PK)
├── age, gender, region, device_type
├── signup_date, tenure_days
├── historical_orders, historical_spend
└── segment_id (FK) → segments

segments
├── segment_id (PK, 1–4)
├── segment_name (At-Risk, Occasional, Frequent, VIP)
├── size, avg_hist_spend

offers
├── offer_id (PK)
├── campaign_type (Mass, Targeted)
├── discount_pct (10–30%)
├── min_spend, budget_cap
├── start_date, end_date
└── channel (Push, Email, In-App)

purchases
├── order_id (PK)
├── customer_id (FK) → customers
├── order_date
├── gross_amount, discount_amount, net_amount
├── used_offer_id (FK, nullable) → offers
└── campaign_type (None, Mass, Targeted)

redemptions
├── redemption_id (PK)
├── customer_id (FK) → customers
├── offer_id (FK) → offers
├── sent_flag (was offer sent? 0/1)
├── redeemed_flag (was coupon redeemed? 0/1)
├── send_date, redeem_date (nullable)
```

### Key Dependencies (Observed Variables)

| Variable | Depends On | Mechanism |
|----------|-----------|-----------|
| `historical_orders` | θ | Poisson(exp(-1.2 + 0.8θ)) |
| `historical_spend` | orders, ω, η | orders × LogNormal(7 + 0.5ω - 0.4η, 0.6) |
| `segment_id` | historical_spend, orders, ω | Quantile partition of value_score |
| `targeted_assignment` | historical_spend, θ | Logistic: σ(-2 + 0.0005×spend + 0.5θ) |
| `daily_orders` | θ, seasonality, payday, weekend | Poisson(exp(-4.6 + 0.8θ + ...)) |
| `gross_amount` | ω, η | LogNormal(7 + 0.5ω - 0.4η, 0.6) |
| `redeemed_flag` | discount_pct, η, θ | Logistic: σ(-3 + 0.08×pct + 0.6η + 0.4θ) |
| `net_amount` | gross_amount, discount_amount | gross - discount |

---

## 📈 Analytical Implications

This dataset supports several analytical workflows:

### 1. Redemption Rate Analysis
**Question:** How do redemption rates vary by segment and campaign type?

**Method:**
```sql
SELECT segment, campaign_type, 
       COUNT(*) as sends,
       SUM(redeemed_flag) as redemptions,
       AVG(redeemed_flag) as redemption_rate
FROM offer_redemption
GROUP BY segment, campaign_type
```

**Expected Finding:** VIP / Frequent segments redeem at higher rates due to higher η (price sensitivity).

### 2. Revenue Decomposition
**Question:** What share of revenue comes from organic vs. promotional purchases?

**Method:**
```sql
SELECT is_promoted,
       COUNT(*) as order_count,
       SUM(net_amount) as total_revenue,
       AVG(net_amount) as aov
FROM purchase_detail
GROUP BY is_promoted
```

**Expected Finding:** Promoted orders have lower net_amount (due to discount), but higher order count → net revenue depends on cannibalization rate.

### 3. Segment-Level Campaign ROI
**Question:** Which segment benefits most from targeted campaigns?

**Method:** Join `campaign_summary` + `offer_redemption` → Segment-level ROI metrics.

**Expected Finding:** Targeted campaigns show ROI bias (appear to outperform mass) due to selection into high-value segments.

### 4. Naive vs. Adjusted Uplift
**Question:** Does naive estimation overstate the true treatment effect?

**Method:**
- Naive: Difference in average net_amount between treated & untreated
- Adjusted: Propensity score matching or inverse probability weighting
- True causal effect: Unknown (requires valid identifying assumptions)

**Expected Finding:** Naive estimate likely **upward-biased** due to targeting into high-propensity customers.

---

## 🧠 Analytical Framework

### Why This Dataset?

The synthetic data embeds **realistic confounding**:
- **Targeted campaigns** are sent to high-value customers AND those with strong purchase propensity
- Naive comparison (Revenue | Targeted) vs. (Revenue | Mass) **overstates** campaign effectiveness
- These high-value customers would have purchased anyway—but the ground truth is known in this controlled environment

This creates an ideal testing ground for analytical techniques:
1. **Naive estimation** → Shows bias (what most practitioners do)
2. **Propensity score matching** → Can partially correct bias
3. **Causal forests** → Can estimate heterogeneous treatment effects
4. **Structural modeling** → Leverages known data generation process

### Common Analysis Scenarios

**Redemption Analysis**: Which segments respond most to discounts?
- Expected: VIP & Frequent segments redeem at higher rates (~12–18%)
- At-Risk: Lower redemption (~5–8%)

**Campaign ROI**: Does the discount revenue cover the cost?
- Mass campaigns: Broad reach, modest conversion
- Targeted campaigns: High conversion, but selected audience (selection bias)

**Revenue Decomposition**: How much comes from promotion vs. organic demand?
- Promoted purchases: Lower net margin (discount applied)
- Organic purchases: Higher margin, lower volume

---

## 💡 Skills Demonstrated

### 1. Synthetic Data Generation
- Built a multi-stage pipeline generating realistic behavioral heterogeneity
- Implemented correlated latent variables affecting observable outcomes
- Applied domain knowledge (payday cycles, seasonal demand, Pareto spending)

### 2. Data Engineering & Quality Assurance
- Designed Medallion architecture (Raw → Cleaned → Views)
- Implemented referential integrity checks across relational tables
- Applied constraint validation (net = gross - discount, redeemed dates logic, etc.)
- Deduplication and standardization logic

### 3. Business Intelligence
- Defined segment-specific KPIs (redemption rate, AOV, revenue concentration)
- Built analytical views for different stakeholder needs (campaign manager, analyst)
- Structured data for BI tool consumption (Tableau, Power BI, etc.)

### 4. Python & Data Science Engineering
- Vectorized NumPy operations for 10K customers × 365 days matrix operations
- Pandas multi-table transformations and complex merge logic
- Modular function design for reusability
- Jupyter-based literate programming with clear narrative flow

---

## 📝 Project Metadata

| Property | Value |
|----------|-------|
| **Author** | Kent Baluyot |
| **Organization** | Eskwelabs EIF Cohort 9 |
| **Date Created** | April 2026 |
| **Status** | Complete |
| **Notebooks** | 2 (Generator + Cleaner) |
| **Output Files** | 8 CSV tables + 3 analytical views |
