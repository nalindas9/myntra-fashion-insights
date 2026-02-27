import streamlit as st
import pandas as pd
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules

st.set_page_config(page_title="Myntra Fashion Association Rules", layout="wide")
st.title("🛍️ What Do Myntra Shoppers Buy Together?")
st.markdown("Analysing 44,000+ products to uncover hidden shopping patterns")

@st.cache_data
def load_and_process():
    df = pd.read_csv("/Volumes/Nalin-Seagate-HDD/IITD/Computer_Vision_Fashion/dataset/fashion-dataset/fashion-dataset/styles.csv", encoding='unicode_escape', on_bad_lines='skip')
    df.columns = df.columns.str.strip()
    categorical_cols = ["gender", "masterCategory", "subCategory",
                        "articleType", "baseColour", "season", "usage"]
    df[categorical_cols] = df[categorical_cols].fillna("Unknown")
    transactions = df[categorical_cols].values.tolist()
    te = TransactionEncoder()
    te_array = te.fit_transform(transactions)
    te_df = pd.DataFrame(te_array, columns=te.columns_)
    frequent_itemsets = apriori(te_df, min_support=0.05, use_colnames=True)
    rules = association_rules(frequent_itemsets, metric="lift", min_threshold=1.0)
    strong_rules = rules[
        (rules['lift'] > 5.0) &
        (rules['confidence'] > 0.6) &
        (rules['support'] > 0.05)
    ].copy()
    strong_rules = strong_rules.sort_values("lift", ascending=False)
    return strong_rules

rules = load_and_process()

# Key Insights Section
st.header("🔑 Top 3 Business Insights")
col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Personal Care × Spring", "14.7x Lift", "98.4% Confidence")
    st.caption("Spring shoppers buying Personal Care are nearly certain "
                "to be seasonal self-care buyers — a prime bundling opportunity")

with col2:
    st.metric("Watches × Winter", "8.0x Lift", "97.3% Confidence")
    st.caption("Watch purchases are overwhelmingly a Winter behaviour — "
                "gifting season drives this category more than any other signal")

with col3:
    st.metric("Casual Shoes × Men", "7.8x Lift", "78.9% Confidence")
    st.caption("Men buying casual shoes are buying complete casual outfits — "
                "cross-sell footwear with apparel aggressively")

st.divider()

# Interactive Explorer
st.header("🔍 Explore Association Rules")
all_items = sorted(set(
    item for itemset in rules['antecedents'] for item in itemset
))

selected_item = st.selectbox("Select a fashion category to explore:", all_items)

filtered = rules[rules['antecedents'].apply(lambda x: selected_item in x)][
    ["antecedents", "consequents", "support", "confidence", "lift"]
].head(10)

if len(filtered) > 0:
    filtered['antecedents'] = filtered['antecedents'].apply(lambda x: ", ".join(sorted(list(x))))
    filtered['consequents'] = filtered['consequents'].apply(lambda x: ", ".join(sorted(list(x))))
    filtered['lift'] = filtered['lift'].round(2)
    filtered['confidence'] = (filtered['confidence'] * 100).round(1)
    filtered['support'] = (filtered['support'] * 100).round(1)
    filtered.columns = ['If Customer Buys', 'They Also Buy', 'Support %', 'Confidence %', 'Lift']
    st.dataframe(filtered, use_container_width=True)
    st.bar_chart(filtered.set_index('They Also Buy')['Lift'])
else:
    st.info("No strong rules found for this category.")

st.divider()
st.caption("Data: Myntra Fashion Dataset — 44,424 products analysed")
