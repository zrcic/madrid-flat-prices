"""Web app: what would this Madrid flat have been listed for in 2018?"""

import textwrap

import gradio as gr
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from madrid_model import MadridModel

model = MadridModel()
CONDITIONS = {"Good": "good", "New": "new", "To renovate": "to renovate"}
EXTRAS = {
    "Lift": "haslift", "Faces the street (exterior)": "is_exterior", "Terrace": "hasterrace",
    "Air conditioning": "hasairconditioning", "Parking space included": "hasparkingspace",
    "Swimming pool": "hasswimmingpool", "Doorman": "hasdoorman", "Garden": "hasgarden",
    "Top floor": "isintopfloor", "Built-in wardrobes": "haswardrobe", "Box room": "hasboxroom",
}
DEFAULT_EXTRAS = ["Lift", "Faces the street (exterior)", "Built-in wardrobes"]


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
              + [textwrap.fill(step, 12) + "\n×{:.2f}".format(m) for step, m in zip(middle.step, middle.multiplier)]
              + ["prediction"])
    top = max(start + middle.euros.cumsum().max(), steps.euros.iloc[-1])
    ax.set_ylim(0, top / 1000 * 1.12)
    ax.set_xticks(range(len(labels)), labels, fontsize=7.5)
    ax.set_ylabel("thousand €")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def estimate(neighborhood, size, bedrooms, bathrooms, floor, condition, extras,
             building_year, building_floors, building_flats, building_quality):
    flat = {
        "neighborhood": neighborhood, "constructedarea": size, "roomnumber": bedrooms, "bathnumber": bathrooms,
        "floorclean": floor, "condition": CONDITIONS[condition], "amenities": "kitchen and furniture", "quarter": "Q4",
        "cadconstructionyear": building_year, "cadmaxbuildingfloor": building_floors,
        "caddwellingcount": building_flats, "cadastralqualityid": building_quality,
        "isstudio": int(bedrooms == 0), "isduplex": 0, "parking_price": 0,
        **{column: int(label in extras) for label, column in EXTRAS.items()},
    }
    price, steps = model.predict(flat)
    low, high = price * 0.9, price * 1.1
    text = (f"## €{price:,.0f}\n"
            f"Predicted **asking price in late 2018**: €{price / size:,.0f} per m². "
            f"Half of the flats the model was tested on were within 10% (here €{low:,.0f}–€{high:,.0f}), "
            f"four in five within 20%.")
    table = steps.assign(
        multiplier=steps.multiplier.map(lambda m: "" if m is None or m != m else f"×{m:.2f}"),
        euros=[f"€{e:,.0f}" if i in (0, len(steps) - 1) else f"{e:+,.0f} €" for i, e in enumerate(steps.euros)],
    ).rename(columns={"step": "", "multiplier": "multiplier", "euros": "effect"})
    fig = breakdown_chart(steps)
    return text, fig, table


def building_for(neighborhood):
    b = model.building_defaults(neighborhood)
    return (gr.update(value=round(b["cadconstructionyear"])), gr.update(value=round(b["cadmaxbuildingfloor"])),
            gr.update(value=round(b["caddwellingcount"])), gr.update(value=round(b["cadastralqualityid"])))


with gr.Blocks(title="Madrid flat prices 2018") as demo:
    gr.Markdown(
        "# What would this Madrid flat have been listed for?\n"
        "An XGBoost model trained on 43,726 flats listed for sale on idealista in Madrid in **2018**. "
        "It predicts **asking prices from 2018**, not today's prices. "
        "The flat is placed in the middle of the neighborhood you choose.")
    with gr.Row():
        with gr.Column():
            choices = model.neighborhood_choices()
            neighborhood = gr.Dropdown(choices, value="Palos de Moguer", label="Neighborhood (district)")
            size = gr.Slider(20, 400, value=84, step=1, label="Size (m²)")
            with gr.Row():
                bedrooms = gr.Slider(0, 8, value=3, step=1, label="Bedrooms (0 = studio)")
                bathrooms = gr.Slider(1, 6, value=1, step=1, label="Bathrooms")
            floor = gr.Slider(-1, 15, value=2, step=1, label="Floor (0 = ground floor)")
            condition = gr.Radio(list(CONDITIONS), value="Good", label="Condition")
            extras = gr.CheckboxGroup(list(EXTRAS), value=DEFAULT_EXTRAS, label="Has")
            with gr.Accordion("Building (from the land registry; defaults: typical for the neighborhood)", open=False):
                defaults = model.building_defaults("Palos de Moguer")
                building_year = gr.Slider(1850, 2018, value=round(defaults["cadconstructionyear"]), step=1, label="Year built")
                building_floors = gr.Slider(1, 25, value=round(defaults["cadmaxbuildingfloor"]), step=1, label="Floors in the building")
                building_flats = gr.Slider(1, 300, value=round(defaults["caddwellingcount"]), step=1, label="Flats in the building")
                building_quality = gr.Slider(1, 9, value=round(defaults["cadastralqualityid"]), step=1,
                                             label="Land registry quality score (1 = best, 9 = most basic)")
            button = gr.Button("Estimate", variant="primary")
        with gr.Column():
            result = gr.Markdown()
            chart = gr.Plot(label="Why this price: from a typical flat to this one")
            table = gr.Dataframe(label="Breakdown", interactive=False)
            gr.Markdown(
                "Each factor multiplies the price. The model can explain every prediction this way "
                "(XGBoost SHAP values, grouped into six factors).\n\n"
                "Data: [idealista18](https://github.com/paezha/idealista18) (Rey-Blanco, Arbués, López and Páez, 2024), "
                "ODbL 1.0. Code: [madrid-flat-prices](https://github.com/zrcic/madrid-flat-prices).")

    inputs = [neighborhood, size, bedrooms, bathrooms, floor, condition, extras,
              building_year, building_floors, building_flats, building_quality]
    neighborhood.change(building_for, neighborhood, [building_year, building_floors, building_flats, building_quality])
    button.click(estimate, inputs, [result, chart, table])
    demo.load(estimate, inputs, [result, chart, table])

if __name__ == "__main__":
    demo.launch()
