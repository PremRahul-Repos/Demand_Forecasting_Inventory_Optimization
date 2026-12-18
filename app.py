from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px

# --------------------------------------------------
# Configuration and styling
# --------------------------------------------------
st.set_page_config(
    page_title="Demand Intelligence | Forecasting & Inventory",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded",
)

PROJECT_DIR = Path(__file__).resolve().parent
PROCESSED_DIR = PROJECT_DIR / "processed"

st.markdown(
    """
    <style>
        :root {
            --navy: #101a36;
            --navy-2: #17264a;
            --teal: #20c6b7;
            --cyan: #55d6e8;
            --muted: #9aa9c5;
        }
        .stApp {
            background: linear-gradient(135deg, #0b1227 0%, #101a36 55%, #122344 100%);
        }
        [data-testid="stHeader"] {
            background: rgba(11, 18, 39, 0.92);
        }
        .block-container {
            padding-top: 1.35rem;
            padding-bottom: 2.5rem;
            max-width: 1600px;
        }
        [data-testid="stSidebar"] {
            background: #0a1228;
            border-right: 1px solid rgba(128, 164, 207, 0.18);
        }
        [data-testid="stSidebar"] * {
            color: #e6edf9;
        }
        [data-testid="stSidebar"] [data-testid="stRadio"] label {
            padding: 0.45rem 0.55rem;
            border-radius: 8px;
        }
        [data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
            background: rgba(85, 214, 232, 0.10);
        }
        .hero {
            padding: 1.35rem 1.6rem;
            border: 1px solid rgba(85, 214, 232, 0.22);
            border-radius: 16px;
            background: linear-gradient(110deg, #17264a 0%, #123b60 58%, #087f86 100%);
            color: white;
            margin-bottom: 1.2rem;
            box-shadow: 0 12px 30px rgba(0, 0, 0, 0.20);
        }
        .hero h1 { color: #ffffff; margin-bottom: 0.35rem; }
        .hero p { color: #d1e8f5; margin-bottom: 0; }
        .section-note { color: #a8b8d2; font-size: 0.9rem; }
        h1, h2, h3, h4 { color: #f2f6ff; }
        p, label, .stMarkdown, [data-testid="stCaptionContainer"] {
            color: #d7e1f2;
        }
        [data-testid="stMetric"] {
            background: linear-gradient(145deg, rgba(25, 42, 78, 0.96), rgba(17, 31, 59, 0.96));
            border: 1px solid rgba(127, 164, 211, 0.18);
            padding: 1rem 1.1rem;
            border-radius: 14px;
            box-shadow: 0 6px 18px rgba(0, 0, 0, 0.14);
        }
        [data-testid="stMetricLabel"] { color: #aebed7; }
        [data-testid="stMetricValue"] { color: #f7fbff; }
        [data-testid="stDataFrame"], [data-testid="stTable"] {
            border: 1px solid rgba(127, 164, 211, 0.20);
            border-radius: 12px;
            overflow: hidden;
        }
        [data-testid="stExpander"] {
            background: rgba(22, 37, 70, 0.72);
            border: 1px solid rgba(127, 164, 211, 0.18);
            border-radius: 12px;
        }
        [data-testid="stAlert"] { border-radius: 12px; }
        /* Prominent, reference-inspired data tables: a distinct information panel */
        .demand-table-wrap {
            width: 100%;
            overflow-x: auto;
            margin: 0.75rem 0 1.25rem;
            border: 1px solid #344b72;
            border-radius: 12px;
            background: #121d38;
            box-shadow: 0 8px 24px rgba(0, 0, 0, 0.22);
        }
        table.demand-theme-table {
            width: 100%;
            border-collapse: separate;
            border-spacing: 0;
            color: #eaf1ff;
            font-size: 0.91rem;
            font-variant-numeric: tabular-nums;
        }
        table.demand-theme-table thead th {
            background: #202b50;
            color: #dce9ff;
            font-weight: 650;
            text-align: left;
            white-space: nowrap;
            padding: 0.85rem 0.9rem;
            border-bottom: 1px solid #20c6b7;
        }
        table.demand-theme-table tbody td {
            background: #151f3c;
            color: #e5ecfa;
            padding: 0.8rem 0.9rem;
            border-bottom: 1px solid #2b3a5c;
            white-space: nowrap;
        }
        table.demand-theme-table tbody tr:nth-child(even) td {
            background: #192646;
        }
        table.demand-theme-table tbody tr:hover td {
            background: #24365d;
        }
        table.demand-theme-table tbody tr:last-child td {
            border-bottom: 0;
        }
        div[data-baseweb="select"] > div,
        div[data-baseweb="input"] > div {
            background: #17264a;
            border-color: #344b72;
        }
        /* Move only the expanded sidebar's native collapse control to the divider midpoint.
           Leave the collapsed/reopen control under Streamlit's own positioning so it
           does not appear as a second button while the sidebar is open. */
        [data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] {
            position: fixed !important;
            top: 50% !important;
            left: 21rem !important;
            transform: translate(-50%, -50%) !important;
            z-index: 999999 !important;
            pointer-events: auto !important;
        }
        [data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] button {
            cursor: pointer !important;
            background: #17264a !important;
            color: #e6edf9 !important;
            border: 1px solid #344b72 !important;
            border-radius: 8px !important;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------
# Data loading
# --------------------------------------------------
@st.cache_data
def load_csv(filename):
    path = PROCESSED_DIR / filename
    if not path.exists():
        return None
    return pd.read_csv(path)


forecasts = load_csv("multi_series_recursive_forecasts.csv")
inventory = load_csv("inventory_optimization_summary.csv")
model_comparison = load_csv("multi_series_rf_vs_moving_average.csv")
single_series_comparison = load_csv("forecast_model_comparison.csv")


# --------------------------------------------------
# Helpers
# --------------------------------------------------
def show_missing_file(filename):
    st.warning(f"Could not find `{filename}` in the `processed` folder.")


def format_number(value, decimals=0):
    if pd.isna(value):
        return "—"
    return f"{value:,.{decimals}f}"


def display_table(data):
    """Render a compact HTML table styled to match the navy/teal dashboard."""
    table_html = data.to_html(
        index=False,
        escape=True,
        border=0,
        classes="demand-theme-table",
        na_rep="—",
        float_format=lambda value: f"{value:,.2f}",
    )
    st.markdown(
        f"""
        <div class="demand-table-wrap">
            {table_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def clean_series_label(series_id):
    return str(series_id).replace("_validation", "")


def reset_upload_state():
    for key in (
        "stock_upload_widget",
        "up_product",
        "up_units",
        "up_date",
        "up_stock",
        "up_lead_days",
        "up_buffer_days",
        "up_calculate",
        "uploaded_reorder_result",
    ):
        st.session_state.pop(key, None)


def lock_chart_view(fig, y_values=None, height=390):
    """Keep charts visually stable: no zoom/pan, fixed axes, and no responsive resize."""
    finite_values = pd.to_numeric(pd.Series(y_values), errors="coerce").dropna() if y_values is not None else pd.Series(dtype=float)
    ymax = float(finite_values.max()) if not finite_values.empty else 1.0
    ymax = max(1.0, ymax * 1.08)
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True, rangemode="tozero", range=[0, ymax])
    fig.update_layout(
        autosize=False,
        height=height,
        dragmode=False,
        uirevision="fixed-chart-view",
    )
    return fig


# Prepare reusable data
forecast_data = None
if forecasts is not None:
    forecast_data = forecasts.copy()
    forecast_data["date"] = pd.to_datetime(forecast_data["date"], errors="coerce")


inventory_data = inventory.copy() if inventory is not None else None
if inventory_data is not None and "series_id" in inventory_data.columns:
    inventory_data["series_label"] = inventory_data["series_id"].map(clean_series_label)


# --------------------------------------------------
# Sidebar
# --------------------------------------------------
with st.sidebar:
    st.markdown("## 📦 DIIO\nDemand Intelligence & Inventory Optimization")
    st.caption("Retail forecasting & inventory planning")
    st.divider()

    page = st.radio(
        "Navigate",
        [
            "Overview",
            "Demand & Replenishment",
            "Upload Stock File",
            "Forecast Analysis",
            "Inventory Optimization",
            "Model Comparison",
        ],
    )

    st.divider()
    st.caption("**Project Dataset**")
    st.caption("M5 Forecasting dataset")
    


# --------------------------------------------------
# Header
# --------------------------------------------------
st.markdown(
    """
    <div class="hero">
        <h1>Demand Forecasting & Inventory Optimization</h1>
        <div class="header-underline"></div>
    </div>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------
# Overview
# --------------------------------------------------
if page == "Overview":
    st.subheader("Project Overview")
    st.markdown(
        '<p class="section-note">A forecasting workflow built around five selected M5 product-store series.</p>',
        unsafe_allow_html=True,
    )

    if forecast_data is None:
        show_missing_file("multi_series_recursive_forecasts.csv")
    else:
        total_series = forecast_data["series_id"].nunique()
        total_days = forecast_data["date"].nunique()
        total_actual = forecast_data["actual_units"].sum()
        total_forecast = forecast_data["recursive_rf_forecast"].sum()

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Product-store series", format_number(total_series))
        col2.metric("Forecast horizon", f"{total_days} days")
        col3.metric("Actual demand", format_number(total_actual))
        col4.metric("Forecast demand", format_number(total_forecast))

        st.divider()
        left, right = st.columns([1.5, 1])

        with left:
            st.markdown("### Actual vs forecast demand")
            overview_chart = (
                forecast_data.groupby("date")[["actual_units", "recursive_rf_forecast"]]
                .sum()
                .rename(
                    columns={
                        "actual_units": "Actual demand",
                        "recursive_rf_forecast": "Forecast demand",
                    }
                )
            )
            overview_fig = px.line(
                overview_chart.reset_index(),
                x="date",
                y=["Actual demand", "Forecast demand"],
                title=None,
                template="plotly_dark",
            )
            overview_fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                margin=dict(l=10, r=10, t=15, b=10),
                legend_title_text="",
                xaxis_title="Date",
                yaxis_title="Units",
                dragmode=False,
            )
            lock_chart_view(
                overview_fig,
                pd.concat([overview_chart["Actual demand"], overview_chart["Forecast demand"]]),
                height=420,
            )
            st.plotly_chart(
                overview_fig,
                use_container_width=True,
                config={"scrollZoom": False, "displayModeBar": False, "doubleClick": False, "responsive": False},
            )

        with right:
            st.markdown("### Forecast demand by series")
            series_totals = (
                forecast_data.groupby("series_id", as_index=False)
                .agg(
                    actual_units=("actual_units", "sum"),
                    forecast_units=("recursive_rf_forecast", "sum"),
                )
                .sort_values("forecast_units", ascending=False)
            )
            series_totals["series_id"] = series_totals["series_id"].map(clean_series_label)
            series_fig = px.bar(
                series_totals,
                x="series_id",
                y="forecast_units",
                template="plotly_dark",
            )
            series_fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                margin=dict(l=10, r=10, t=15, b=10),
                xaxis_title="Product-store series",
                yaxis_title="Forecast units",
                dragmode=False,
            )
            lock_chart_view(series_fig, series_totals["forecast_units"], height=420)
            st.plotly_chart(
                series_fig,
                use_container_width=True,
                config={"scrollZoom": False, "displayModeBar": False, "doubleClick": False, "responsive": False},
            )

        with st.expander("View forecast records"):
            display_table(forecast_data)

    st.info(
        "Inventory estimates use illustrative assumptions. Lead time and service level "
        "should be confirmed with business-specific data before operational use."
    )


# --------------------------------------------------
# Demand and replenishment
# --------------------------------------------------
elif page == "Demand & Replenishment":
    st.subheader("Demand & Replenishment")
    st.markdown(
        '<p class="section-note">Identify the selected items with the highest forecast demand and estimate replenishment needs.</p>',
        unsafe_allow_html=True,
    )

    if forecast_data is None:
        show_missing_file("multi_series_recursive_forecasts.csv")
    elif inventory_data is None:
        show_missing_file("inventory_optimization_summary.csv")
    else:
        demand_totals = (
            forecast_data.groupby("series_id", as_index=False)
            .agg(
                actual_28d=("actual_units", "sum"),
                forecast_28d=("recursive_rf_forecast", "sum"),
                avg_forecast_daily=("recursive_rf_forecast", "mean"),
            )
        )

        inventory_columns = [
            column for column in
            ["series_id", "safety_stock", "reorder_point", "lead_time_demand"]
            if column in inventory_data.columns
        ]
        demand_table = demand_totals.merge(
            inventory_data[inventory_columns],
            on="series_id",
            how="left",
        )
        demand_table["forecast_difference"] = (
            demand_table["forecast_28d"] - demand_table["actual_28d"]
        )
        demand_table = demand_table.sort_values("forecast_28d", ascending=False)
        demand_table["series_id"] = demand_table["series_id"].map(clean_series_label)

        st.markdown("### Which items have the most forecast demand?")
        st.caption("Ranked by total forecast units over the 28-day horizon.")
        ranked_chart = demand_table.set_index("series_id")[["forecast_28d"]]
        ranked_fig = px.bar(
            demand_table,
            x="series_id",
            y="forecast_28d",
            template="plotly_dark",
        )
        ranked_fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(l=10, r=10, t=15, b=10),
            xaxis_title="Product-store series",
            yaxis_title="Forecast units (28 days)",
            dragmode=False,
        )
        lock_chart_view(ranked_fig, demand_table["forecast_28d"], height=390)
        st.plotly_chart(
            ranked_fig,
            use_container_width=True,
            config={"scrollZoom": False, "displayModeBar": False, "doubleClick": False, "responsive": False},
        )

        display_table(
            demand_table.rename(
                columns={
                    "series_id": "Product-store series",
                    "actual_28d": "Actual demand (28d)",
                    "forecast_28d": "Forecast demand (28d)",
                    "avg_forecast_daily": "Avg. forecast per day",
                    "safety_stock": "Estimated safety stock",
                    "reorder_point": "Estimated reorder point",
                    "lead_time_demand": "Lead-time demand",
                    "forecast_difference": "Forecast minus actual",
                }
            ).round(2)
        )

        st.divider()
        st.markdown("### Estimate how many units to order")

        series_lookup = sorted(forecast_data["series_id"].unique())
        selected_series = st.selectbox(
            "Choose a product-store series",
            series_lookup,
            format_func=clean_series_label,
            key="replenishment_series",
        )

        selected_inventory = inventory_data[
            inventory_data["series_id"] == selected_series
        ]

        if selected_inventory.empty or "reorder_point" not in selected_inventory.columns:
            st.warning("No reorder point is available for this series.")
        else:
            reorder_point = float(selected_inventory.iloc[0]["reorder_point"])
            safety_stock = (
                float(selected_inventory.iloc[0]["safety_stock"])
                if "safety_stock" in selected_inventory.columns
                else np.nan
            )
            available_stock = st.number_input(
                "Current inventory available (units)",
                min_value=0,
                value=0,
                step=1,
                help="Enter on-hand inventory. Include incoming stock separately when you know it.",
            )
            suggested_order = max(0, int(np.ceil(reorder_point - available_stock)))

            metric1, metric2, metric3 = st.columns(3)
            metric1.metric("Estimated reorder point", f"{reorder_point:,.0f} units")
            metric2.metric("Current inventory", f"{available_stock:,.0f} units")
            metric3.metric("Suggested order quantity", f"{suggested_order:,.0f} units")

            if available_stock <= reorder_point:
                st.warning(
                    f"Inventory is at or below the estimated reorder point. "
                    f"Illustrative order quantity: {suggested_order:,.0f} units."
                )
            else:
                st.success("Current inventory is above the estimated reorder point; no replenishment is indicated by this simple rule.")

            st.caption(
                "Suggested quantity = max(0, reorder point − current inventory). "
                "This simple estimate does not account for incoming orders, pack sizes, "
                "minimum order quantities, or supplier constraints."
            )


# --------------------------------------------------
# --------------------------------------------------
# Upload stock file
# --------------------------------------------------
elif page == "Upload Stock File":
    st.subheader("Upload Stock & Sales Data")
    st.markdown(
        '<p class="section-note">Upload sales history and optionally current inventory to calculate demand-based reorder recommendations.</p>',
        unsafe_allow_html=True,
    )
    st.info(
        "Required: a product identifier and numeric units-sold/demand column. "
        "For suggested order quantities, include current stock for each product. "
        "One row per product-date or sales transaction is suitable."
    )
    uploaded_file = st.file_uploader(
        "Choose a CSV or Excel file",
        type=["csv", "xlsx", "xls"],
        key="stock_upload_widget",
    )
    st.button("Reset upload", on_click=reset_upload_state, key="up_reset")

    if uploaded_file is not None:
        try:
            if uploaded_file.name.lower().endswith(".csv"):
                upload_df = pd.read_csv(uploaded_file)
            else:
                upload_df = pd.read_excel(uploaded_file)

            if upload_df.empty:
                st.error("The uploaded file contains no data.")
            else:
                st.markdown("### File preview")
                display_table(upload_df.head(10))

                cols = upload_df.columns.tolist()
                product_col = st.selectbox("Product ID / name column", cols, key="up_product")
                numeric_cols = [
                    c for c in cols
                    if c != product_col and pd.api.types.is_numeric_dtype(upload_df[c])
                ]
                if not numeric_cols:
                    st.error("No numeric columns found. Please include a units-sold column.")
                else:
                    units_col = st.selectbox("Units sold / demand column", numeric_cols, key="up_units")
                    date_options = ["— No date column —"] + [c for c in cols if c != product_col]
                    date_col = st.selectbox("Date column (optional)", date_options, key="up_date")
                    stock_options = ["— No current stock column —"] + [
                        c for c in numeric_cols if c != units_col
                    ]
                    stock_col = st.selectbox("Current stock column (optional)", stock_options, key="up_stock")
                    lead_days = st.number_input(
                        "Supplier lead time (days)", min_value=1, max_value=365, value=7, step=1,
                        key="up_lead_days",
                    )
                    buffer_days = st.number_input(
                        "Extra safety-stock coverage (days)", min_value=0, max_value=365, value=3, step=1,
                        key="up_buffer_days",
                    )

                    if st.button("Generate reorder recommendations", type="primary", key="up_calculate"):
                        work = upload_df.copy()
                        work[units_col] = pd.to_numeric(work[units_col], errors="coerce").fillna(0)
                        if date_col != "— No date column —":
                            parsed_dates = pd.to_datetime(work[date_col], errors="coerce")
                            valid_dates = parsed_dates.dropna()
                            if valid_dates.empty:
                                st.error("The selected date column could not be interpreted as dates.")
                                st.stop()
                            history_days = max(
                                1, (valid_dates.max().normalize() - valid_dates.min().normalize()).days + 1
                            )
                        else:
                            history_days = 30
                            st.warning("No date column selected; assuming 30 days of sales history.")

                        result = (
                            work.groupby(product_col, dropna=False)[units_col]
                            .sum()
                            .rename("historical_units_sold")
                            .reset_index()
                        )
                        result["average_daily_demand"] = result["historical_units_sold"] / history_days
                        result["lead_time_demand"] = result["average_daily_demand"] * lead_days
                        result["estimated_safety_stock"] = result["average_daily_demand"] * buffer_days
                        result["target_stock"] = result["lead_time_demand"] + result["estimated_safety_stock"]

                        if stock_col != "— No current stock column —":
                            stock = (
                                work.groupby(product_col, dropna=False)[stock_col]
                                .last()
                                .rename("current_stock")
                                .reset_index()
                            )
                            result = result.merge(stock, on=product_col, how="left")
                            result["suggested_order_qty"] = np.ceil(
                                (result["target_stock"] - result["current_stock"].fillna(0)).clip(lower=0)
                            ).astype(int)

                        st.session_state["uploaded_reorder_result"] = result.sort_values(
                            "suggested_order_qty" if "suggested_order_qty" in result.columns else "target_stock",
                            ascending=False,
                        )

                    result = st.session_state.get("uploaded_reorder_result")
                    if result is not None:
                        st.markdown("### Reorder recommendations")
                        display_table(result.round(2))
                        st.download_button(
                            "Download recommendations (CSV)",
                            data=result.to_csv(index=False).encode("utf-8"),
                            file_name="reorder_recommendations.csv",
                            mime="text/csv",
                        )
                        if "suggested_order_qty" not in result.columns:
                            st.warning(
                                "Current stock was not provided, so this shows target stock based on demand—not an order quantity."
                            )
                        st.caption(
                            "Estimate: average daily demand × (lead time + safety days), less current stock when supplied. "
                            "This does not account for incoming purchase orders, seasonality, pack sizes, or minimum order quantities."
                        )
        except Exception as exc:
            st.error(f"Unable to read or process the uploaded file: {exc}")


# Forecast analysis
# --------------------------------------------------
elif page == "Forecast Analysis":
    st.subheader("Forecast Analysis")
    st.markdown(
        '<p class="section-note">Compare actual demand with recursive Random Forest forecasts for a selected series.</p>',
        unsafe_allow_html=True,
    )

    if forecast_data is None:
        show_missing_file("multi_series_recursive_forecasts.csv")
    else:
        selected_series = st.selectbox(
            "Product-store series",
            sorted(forecast_data["series_id"].unique()),
            format_func=clean_series_label,
            key="forecast_series",
        )

        selected_data = (
            forecast_data[forecast_data["series_id"] == selected_series]
            .sort_values("date")
            .copy()
        )

        actual_total = selected_data["actual_units"].sum()
        forecast_total = selected_data["recursive_rf_forecast"].sum()
        difference = forecast_total - actual_total
        wape = (
            selected_data["actual_units"].sub(
                selected_data["recursive_rf_forecast"]
            ).abs().sum()
            / actual_total
            * 100
            if actual_total != 0
            else float("nan")
        )

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Actual units", format_number(actual_total))
        col2.metric("Forecast units", format_number(forecast_total))
        col3.metric("Forecast difference", format_number(difference))
        col4.metric("WAPE", f"{wape:.2f}%" if pd.notna(wape) else "—")

        st.markdown("### Daily demand")
        chart_data = selected_data.set_index("date")[
            ["actual_units", "recursive_rf_forecast"]
        ].rename(
            columns={
                "actual_units": "Actual demand",
                "recursive_rf_forecast": "Random Forest forecast",
            }
        )
        forecast_fig = px.line(
            chart_data.reset_index(),
            x="date",
            y=list(chart_data.columns),
            template="plotly_dark",
        )
        forecast_fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(l=10, r=10, t=15, b=10),
            xaxis_title="Date",
            yaxis_title="Units",
            dragmode=False,
        )
        lock_chart_view(
            forecast_fig,
            pd.concat([chart_data[c] for c in chart_data.columns]),
            height=420,
        )
        st.plotly_chart(
            forecast_fig,
            use_container_width=True,
            config={"scrollZoom": False, "displayModeBar": False, "doubleClick": False, "responsive": False},
        )

        with st.expander("View daily forecast data"):
            display_table(selected_data)

# --------------------------------------------------
# Inventory optimization
# --------------------------------------------------
elif page == "Inventory Optimization":
    st.subheader("Inventory Optimization")
    st.markdown(
        '<p class="section-note">Illustrative safety stock and reorder point estimates for selected product-store series.</p>',
        unsafe_allow_html=True,
    )

    if inventory_data is None:
        show_missing_file("inventory_optimization_summary.csv")
    else:
        st.warning(
            "Assumptions: 7-day supplier lead time and 95% service level. "
            "These are project assumptions, not values supplied by the dataset."
        )

        col1, col2, col3 = st.columns(3)
        col1.metric("Series analyzed", format_number(inventory_data["series_id"].nunique()))
        col2.metric("Average safety stock", format_number(inventory_data["safety_stock"].mean()))
        col3.metric("Average reorder point", format_number(inventory_data["reorder_point"].mean()))

        if {"series_id", "reorder_point"}.issubset(inventory_data.columns):
            st.markdown("### Estimated reorder points")
            reorder_fig = px.bar(
                inventory_data,
                x="series_id",
                y="reorder_point",
                template="plotly_dark",
            )
            reorder_fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                margin=dict(l=10, r=10, t=15, b=10),
                xaxis_title="Product-store series",
                yaxis_title="Reorder point (units)",
                dragmode=False,
            )
            lock_chart_view(reorder_fig, inventory_data["reorder_point"], height=390)
            st.plotly_chart(
                reorder_fig,
                use_container_width=True,
                config={"scrollZoom": False, "displayModeBar": False, "doubleClick": False, "responsive": False},
            )

        if {"series_id", "safety_stock"}.issubset(inventory_data.columns):
            st.markdown("### Estimated safety stock")
            safety_fig = px.bar(
                inventory_data,
                x="series_id",
                y="safety_stock",
                template="plotly_dark",
            )
            safety_fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                margin=dict(l=10, r=10, t=15, b=10),
                xaxis_title="Product-store series",
                yaxis_title="Safety stock (units)",
                dragmode=False,
            )
            lock_chart_view(safety_fig, inventory_data["safety_stock"], height=390)
            st.plotly_chart(
                safety_fig,
                use_container_width=True,
                config={"scrollZoom": False, "displayModeBar": False, "doubleClick": False, "responsive": False},
            )

        with st.expander("View inventory calculations"):
            display_table(inventory_data)

        st.caption(
            "These estimates are preliminary: forecast-error variability is based on "
            "a 28-day validation period and assumes independent daily errors."
        )

# --------------------------------------------------
# Model comparison
# --------------------------------------------------
elif page == "Model Comparison":
    st.subheader("Model Evaluation")
    st.markdown(
        '<p class="section-note">Review saved evaluation results for single-series and multi-series forecasting.</p>',
        unsafe_allow_html=True,
    )

    if model_comparison is not None:
        st.markdown("### Multi-series: Random Forest vs moving average")
        display_table(model_comparison)
    else:
        show_missing_file("multi_series_rf_vs_moving_average.csv")

    st.divider()

    if single_series_comparison is not None:
        st.markdown("### Single-series model comparison")
        display_table(single_series_comparison)
    else:
        show_missing_file("forecast_model_comparison.csv")
