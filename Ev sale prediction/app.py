from flask import Flask, render_template, request
import pandas as pd
import plotly.express as px
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder

app = Flask(__name__)

# Load data once
df = pd.read_csv("data/Ev.csv")

# Ensure proper column names
YEAR_COL = "Year"
SALES_COL = "EV_Sales_Quantity"
STATE_COL = "State"
MONTH_COL = "Month_Name"
VEHICLE_COL = "Vehicle_Type"

@app.route("/", methods=["GET", "POST"])
def dashboard():
    charts = []
    prediction = None
    prediction_chart = None 


    # Group and filter out zero sales
    year_data = df.groupby(YEAR_COL)[SALES_COL].sum().reset_index()
    year_data = year_data[year_data[SALES_COL] > 0]

    # Bar chart: Year vs EV Sales
    fig_bar = px.bar(year_data, x=YEAR_COL, y=SALES_COL, title="EV Sales by Year")
    fig_bar.update_traces(marker_color='indianred')
    bar_chart = fig_bar.to_html(full_html=False, include_plotlyjs=True, config={"responsive": True})
    charts.append(bar_chart)

    # === Pie Chart: State-wise EV Sales with "Other"
    state_data = df.groupby(STATE_COL)[SALES_COL].sum().reset_index()

    # Split into major and others
    major_states = state_data[state_data[SALES_COL] > 89000]
    other_total = state_data[state_data[SALES_COL] <= 89000][SALES_COL].sum()

    # Append "Other" row if needed
    if other_total > 0:
        other_row = pd.DataFrame({STATE_COL: ["Other"], SALES_COL: [other_total]})
        pie_data = pd.concat([major_states, other_row], ignore_index=True)
    else:
        pie_data = major_states

    # Create Pie chart
    fig_pie = px.pie(pie_data, names=STATE_COL, values=SALES_COL, title="EV Sales by State (Grouped)")
    charts.append(fig_pie.to_html(full_html=False, include_plotlyjs=False, config={"responsive": True}))

     # === Line Chart: Month_Name vs EV Sales Quantity
    # Month order list
    month_order = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                   "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

    # Group by Month_Name and sort correctly
    month_data = df.groupby(MONTH_COL)[SALES_COL].sum().reindex(month_order).reset_index()

    # Drop months that are not present in the data
    month_data = month_data.dropna()

    # === Line Chart: Vehicle Type vs Sales over Month
    vehicle_month_data = df.groupby([MONTH_COL, VEHICLE_COL])[SALES_COL].sum().reset_index()
    vehicle_month_data[MONTH_COL] = pd.Categorical(vehicle_month_data[MONTH_COL], categories=month_order, ordered=True)
    vehicle_month_data = vehicle_month_data.sort_values(MONTH_COL)

    fig_vehicle_line = px.line(
        vehicle_month_data,
        x=VEHICLE_COL,
        y=SALES_COL,
        color=VEHICLE_COL,
        markers=True,
        title="Monthly EV Sales by Vehicle Type"
    )
    charts.append(fig_vehicle_line.to_html(full_html=False, include_plotlyjs=False, config={"responsive": True}))
    # === ML PREDICTION SECTION ===
    active_tab = "analytics"
    
    if request.method == "POST":
        active_tab = "prediction"
        year = int(request.form["year"])
        month = request.form["month"]
        state = request.form["state"]
        vehicle_type = request.form["vehicle_type"]

        data = df.copy()
        label_encoders = {}

        for col in [MONTH_COL, STATE_COL, VEHICLE_COL]:
            le = LabelEncoder()
            data[col] = le.fit_transform(data[col])
            label_encoders[col] = le

        X = data[[YEAR_COL, MONTH_COL, STATE_COL, VEHICLE_COL]]
        y = data[SALES_COL]

        model = LinearRegression()
        model.fit(X, y)

        try:
            encoded_input = [
                year,
                label_encoders[MONTH_COL].transform([month])[0],
                label_encoders[STATE_COL].transform([state])[0],
                label_encoders[VEHICLE_COL].transform([vehicle_type])[0],
            ]
            input_df = pd.DataFrame([encoded_input], columns=[YEAR_COL, MONTH_COL, STATE_COL, VEHICLE_COL])
            prediction = round(model.predict(input_df)[0])

        except ValueError as e:
            prediction = f"Error: {str(e)}"
        active_tab = "prediction"
        # Generate predictions for all years up to entered year
        years_range = list(range(df[YEAR_COL].min(), year + 1))
        future_data = []

        for y in years_range:
            encoded_row = [
                y,
                label_encoders[MONTH_COL].transform([month])[0],
                label_encoders[STATE_COL].transform([state])[0],
                label_encoders[VEHICLE_COL].transform([vehicle_type])[0],
            ]
            future_data.append(encoded_row)

        input_df = pd.DataFrame(future_data, columns=[YEAR_COL, MONTH_COL, STATE_COL, VEHICLE_COL])
        predicted_sales = model.predict(input_df)

        # Build line chart of year vs predicted sales
        chart_df = pd.DataFrame({
            "Year": years_range,
            "Predicted_Sales": predicted_sales
        })
        fig_pred_line = px.line(chart_df, x="Year", y="Predicted_Sales", markers=True, title="📈 Predicted EV Sales Over Time")
        prediction_chart = fig_pred_line.to_html(full_html=False, include_plotlyjs=False, config={"responsive": True})


    return render_template("combined.html",
                           charts=charts,
                           prediction=prediction,
                           prediction_chart=prediction_chart,
                           months=sorted(df[MONTH_COL].unique()),
                           states=sorted(df[STATE_COL].unique()),
                           vehicle_types=sorted(df[VEHICLE_COL].unique()),
                           active_tab=active_tab)

if __name__ == "__main__":
    app.run(debug=True)
