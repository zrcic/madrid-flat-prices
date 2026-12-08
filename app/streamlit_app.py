"""Web app: what would this Madrid flat have been listed for in 2018?

Run from the project folder:  streamlit run app/streamlit_app.py
"""

import textwrap

import matplotlib.pyplot as plt
import streamlit as st

from madrid_model import MadridModel

CONDITIONS = {"Good": "good", "New": "new", "To renovate": "to renovate"}
EXTRAS = {
    "Lift": "haslift", "Faces the street (exterior)": "is_exterior", "Terrace": "hasterrace",
    "Air conditioning": "hasairconditioning", "Parking space included": "hasparkingspace",
    "Swimming pool": "hasswimmingpool", "Doorman": "hasdoorman", "Garden": "hasgarden",
    "Top floor": "isintopfloor", "Built-in wardrobes": "haswardrobe", "Box room": "hasboxroom",
}
DEFAULT_EXTRAS = ["Lift", "Faces the street (exterior)", "Built-in wardrobes"]
DEFAULT_NEIGHBORHOOD = "Palos de Moguer"


@st.cache_resource
def load_model() -> MadridModel:
    """Loaded once per server, shared by all visitors."""
    return MadridModel()


def breakdown_chart(steps):
    """Waterfall: typical flat, one bar per factor (up blue, down orange), prediction."""
    middle = steps.iloc[1:-1]
    start = steps.euros.iloc[0]
    bottoms = start + middle.euros.cumsum().shift(fill_value=0)
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.bar(0, start / 1000, color="#999999")
    ax.bar(range(1, len(middle) + 1), middle.euros / 1000, bottom=bottoms / 1000,
           color=["#4C72B0" if e > 0 else "#DD8452" for e in middle.euros])
    ax.bar(len(middle) + 1, steps.euros.iloc[-1] / 1000, color="#333333")
    labels = (["typical\nflat"]
              + [textwrap.fill(step, 12) + f"\n×{m:.2f}" for step, m in zip(middle.step, middle.multiplier)]
              + ["prediction"])
    ax.set_xticks(range(len(labels)), labels, fontsize=7.5)
    top = max(start + middle.euros.cumsum().max(), steps.euros.iloc[-1])
    ax.set_ylim(0, top / 1000 * 1.12)
    ax.set_ylabel("thousand €")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


st.set_page_config(page_title="Madrid flat prices 2018", page_icon="🏠", layout="wide")
model = load_model()

st.title("What would this Madrid flat have been listed for?")
st.markdown("An XGBoost model trained on 43,726 flats listed for sale on idealista in Madrid in **2018**. "
            "It predicts **asking prices from 2018**, not today's prices. "
            "The flat is placed in the middle of the neighborhood you choose.")

left, right = st.columns([1, 1.3], gap="large")

with left:
    choices = dict(model.neighborhood_choices())  # label -> name
    labels = list(choices)
    default = next(label for label, name in choices.items() if name == DEFAULT_NEIGHBORHOOD)
    neighborhood = choices[st.selectbox("Neighborhood (district)", labels, index=labels.index(default))]
    size = st.slider("Size (m²)", 20, 400, 84)
    c1, c2, c3 = st.columns(3)
    bedrooms = c1.number_input("Bedrooms (0 = studio)", 0, 8, 3)
    bathrooms = c2.number_input("Bathrooms", 1, 6, 1)
    floor = c3.number_input("Floor (0 = ground)", -1, 15, 2)
    condition = st.radio("Condition", list(CONDITIONS), horizontal=True)
    extras = st.multiselect("Has", list(EXTRAS), default=DEFAULT_EXTRAS)

    building = model.building_defaults(neighborhood)
    with st.expander("Building (from the land registry; defaults: typical for the neighborhood)"):
        # The key includes the neighborhood, so the defaults change when the neighborhood does.
        year = st.slider("Year built", 1850, 2018, round(building["cadconstructionyear"]), key=f"year-{neighborhood}")
        floors = st.slider("Floors in the building", 1, 25, round(building["cadmaxbuildingfloor"]), key=f"floors-{neighborhood}")
        flats = st.slider("Flats in the building", 1, 300, round(building["caddwellingcount"]), key=f"flats-{neighborhood}")
        quality = st.slider("Land registry quality score (1 = best, 9 = most basic)", 1, 9,
                            round(building["cadastralqualityid"]), key=f"quality-{neighborhood}")

flat = {
    "neighborhood": neighborhood, "constructedarea": size, "roomnumber": bedrooms, "bathnumber": bathrooms,
    "floorclean": floor, "condition": CONDITIONS[condition], "amenities": "kitchen and furniture", "quarter": "Q4",
    "cadconstructionyear": year, "cadmaxbuildingfloor": floors, "caddwellingcount": flats, "cadastralqualityid": quality,
    "isstudio": int(bedrooms == 0), "isduplex": 0, "parking_price": 0,
    **{column: int(label in extras) for label, column in EXTRAS.items()},
}
price, steps = model.predict(flat)

with right:
    st.metric("Predicted asking price, late 2018", f"€{price:,.0f}")
    st.caption(f"€{price / size:,.0f} per m². Half of the flats the model was tested on were within 10% of their asking price "
               f"(here €{price * 0.9:,.0f}–€{price * 1.1:,.0f}), four in five within 20%.")
    st.subheader("Why this price")
    st.pyplot(breakdown_chart(steps))
    table = steps.assign(
        multiplier=["" if m is None or m != m else f"×{m:.2f}" for m in steps.multiplier],
        effect=[f"€{e:,.0f}" if i in (0, len(steps) - 1) else f"{e:+,.0f} €" for i, e in enumerate(steps.euros)],
    )[["step", "multiplier", "effect"]]
    st.dataframe(table, hide_index=True, width="stretch")
    st.caption("Each factor multiplies the price, starting from a typical flat. The model can explain every "
               "prediction this way (XGBoost SHAP values, grouped into six factors). It explains what the model "
               "does, not what causes prices.")

st.divider()
st.caption("Data: [idealista18](https://github.com/paezha/idealista18) (Rey-Blanco, Arbués, López and Páez, 2024), "
           "ODbL 1.0. Code and article: [madrid-flat-prices](https://github.com/zrcic/madrid-flat-prices).")
