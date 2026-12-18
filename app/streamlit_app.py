"""Streamlit UI for Almaty Air: forecast cards, a history + forecast chart, and the agent chat.

Why the app calls the agent tools instead of the model directly: the cards, the chart,
the CLI and the agent then show the very same numbers (same rounding, same AQI
conversion), so a user never sees two different values for one day.

Two modes:
    Demo  the fixed offline world from eval/fixture_world.json (synthetic, no network,
          no model). The default, so the app runs on a clean machine.
    Live  the cached dataset and trained model on disk plus the Open-Meteo weather
          forecast (run `python -m airq fetch` and `python -m airq train` first).

Run:  streamlit run app/streamlit_app.py
"""
from __future__ import annotations

from typing import Any

import matplotlib

matplotlib.use("Agg")  # Headless backend: Streamlit renders the figure, no GUI window is needed.

import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from airq.agent import SUPPORTED_LANGUAGES, AgentResult, ToolContext, execute_tool, run_agent  # noqa: E402
from airq.agent.tools import FORECAST_TOOL, GUIDANCE_TOOL, HISTORY_TOOL, MAX_HISTORY_DAYS  # noqa: E402

DEMO = "Demo (offline fixture world)"
LIVE = "Live (cached data + trained model)"
MODES = (DEMO, LIVE)

HISTORY_DAYS = 21
# WHO 2021 global air quality guideline for the 24-hour mean PM2.5 (AQG level).
# Source: WHO global air quality guidelines (2021). TO VERIFY before the defense.
WHO_24H_PM25 = 15.0

# Official EPA AQI colors, so a category looks the same as on AirNow-style maps.
# TO VERIFY against the EPA Technical Assistance Document (AQI color table).
AQI_COLORS: dict[str, str] = {
    "Good": "#00E400",
    "Moderate": "#FFFF00",
    "Unhealthy for Sensitive Groups": "#FF7E00",
    "Unhealthy": "#FF0000",
    "Very Unhealthy": "#8F3F97",
    "Hazardous": "#7E0023",
}
_DARK_TEXT_CATEGORIES = frozenset({"Good", "Moderate", "Unhealthy for Sensitive Groups"})

# Chart colors: two categorical slots (observed vs forecast) plus neutral ink for the guideline.
OBSERVED_COLOR = "#257de0"
FORECAST_COLOR = "#f47230"
GUIDE_COLOR = "#666666"

VERDICT_LABELS: dict[str, str] = {
    "ok": "✅ OK: outdoor activity is fine",
    "caution": "⚠️ Caution: take it easier, watch for symptoms",
    "reduce": "🟠 Reduce: shorten or lighten outdoor exertion",
    "avoid": "⛔ Avoid: move activities indoors or reschedule",
}

DISCLAIMER = (
    "**About these numbers.** PM2.5 values come from the CAMS global atmospheric model "
    "via the Open-Meteo Air Quality API, not from ground monitoring stations. "
    "Forecasts are statistical estimates: the real value can fall outside the 10–90 % range. "
    "Activity guidance follows US EPA AQI categories and is general information, "
    "**not medical advice**; people with health conditions should follow their doctor's advice."
)


# ---------------------------------------------------------------- data access (through the agent tools)


@st.cache_resource(show_spinner=False)
def _demo_context() -> ToolContext:
    """The eval's fixed world: the same synthetic numbers the agent evaluation uses."""
    from airq.evaluation.agent_eval import WORLD_PATH, build_context, load_world

    return build_context(load_world(WORLD_PATH))


@st.cache_data(ttl=1800, show_spinner=False)
def _cached_weather(days: int) -> pd.DataFrame:
    """One Open-Meteo call per half hour, not one per rerun; failures are not cached and retry."""
    from airq.data import daily_weather_forecast

    return daily_weather_forecast(days)


@st.cache_resource(ttl=3600, show_spinner=False)
def _live_context() -> ToolContext:
    """Missing data or model files become tool errors with a hint, not a crash."""
    from airq.cli import DEFAULT_DATA, DEFAULT_MODEL

    return ToolContext.from_disk(daily_path=DEFAULT_DATA, model_path=DEFAULT_MODEL, fetch_weather=_cached_weather)


def get_context(mode: str) -> ToolContext:
    return _demo_context() if mode == DEMO else _live_context()


def fetch_forecast(ctx: ToolContext) -> dict[str, Any]:
    return execute_tool(FORECAST_TOOL, {"days": 4}, ctx)


def fetch_history(ctx: ToolContext, days: int = HISTORY_DAYS) -> dict[str, Any]:
    return execute_tool(HISTORY_TOOL, {"days": min(days, MAX_HISTORY_DAYS)}, ctx)


# ---------------------------------------------------------------- forecast cards


def category_badge(category: str | None, aqi: int | None = None) -> str:
    """Small colored pill; the label carries the meaning, so color is never the only cue."""
    if not category:
        return "—"
    background = AQI_COLORS.get(category, "#BBBBBB")
    ink = "#111111" if category in _DARK_TEXT_CATEGORIES else "#FFFFFF"
    text = f"AQI {aqi} · {category}" if aqi is not None else category
    return (
        f'<span style="background:{background};color:{ink};padding:2px 8px;'
        f'border-radius:10px;font-size:0.85em;font-weight:600">{text}</span>'
    )


def _interval_text(record: dict[str, Any]) -> str:
    interval = record.get("interval_10_90") or {}
    low, high = interval.get("low"), interval.get("high")
    if not low or not high:
        return "10–90 %: not available"
    return f"10–90 %: {low['pm25']:.1f} – {high['pm25']:.1f} µg/m³"


def _interval_categories(record: dict[str, Any]) -> str | None:
    """Say so when the range spans categories: the day may be better or worse than the median suggests."""
    interval = record.get("interval_10_90") or {}
    low, high = interval.get("low"), interval.get("high")
    if not low or not high or low["category"] == high["category"]:
        return None
    return f"Range spans {low['category']} → {high['category']}"


def render_forecast_cards(forecast: dict[str, Any]) -> None:
    columns = st.columns(len(forecast["forecast"]))
    for column, record in zip(columns, forecast["forecast"]):
        with column, st.container(border=True):
            day = pd.Timestamp(record["date"])
            title = "Today" if record["lead"] == "D+0" else day.strftime("%A")
            st.markdown(f"**{title}** · {record['lead']}  \n{day:%d %b %Y}")
            st.metric("PM2.5 median (p50)", f"{record['pm25']:.1f} µg/m³")
            st.caption(_interval_text(record))
            st.markdown(category_badge(record.get("category"), record.get("aqi")), unsafe_allow_html=True)
            spans = _interval_categories(record)
            if spans:
                st.caption(spans)


# ---------------------------------------------------------------- chart


def _history_series(history: dict[str, Any] | None) -> pd.Series:
    """Missing days stay NaN, so the line shows a gap instead of an invented value."""
    if not history or not history.get("ok"):
        return pd.Series(dtype=float)
    days = history["days"]
    values = [d.get("pm25_mean") for d in days]
    index = pd.DatetimeIndex([d["date"] for d in days])
    return pd.Series([float("nan") if v is None else v for v in values], index=index, dtype=float)


def _forecast_frame(forecast: dict[str, Any] | None) -> pd.DataFrame:
    if not forecast or not forecast.get("ok"):
        return pd.DataFrame(columns=["p10", "p50", "p90"], dtype=float)
    rows = []
    for record in forecast["forecast"]:
        interval = record.get("interval_10_90") or {}
        low, high = interval.get("low"), interval.get("high")
        rows.append({
            "date": pd.Timestamp(record["date"]),
            "p10": low["pm25"] if low else float("nan"),
            "p50": record["pm25"],
            "p90": high["pm25"] if high else float("nan"),
        })
    return pd.DataFrame(rows).set_index("date")


def forecast_figure(history: dict[str, Any] | None, forecast: dict[str, Any] | None) -> Figure:
    """Observed daily means, the forecast median with its 10–90 % band, and the WHO 24-h guideline."""
    observed = _history_series(history)
    predicted = _forecast_frame(forecast)
    fig, ax = plt.subplots(figsize=(10, 4.2), dpi=110)
    if not observed.empty:
        ax.plot(observed.index, observed.values, color=OBSERVED_COLOR, linewidth=2,
                marker="o", markersize=4, label="Observed daily mean (CAMS)")
    if not predicted.empty:
        ax.fill_between(predicted.index, predicted["p10"], predicted["p90"], color=FORECAST_COLOR,
                        alpha=0.22, linewidth=0, label="Forecast 10–90 % range")
        ax.plot(predicted.index, predicted["p50"], color=FORECAST_COLOR, linewidth=2,
                marker="o", markersize=5, label="Forecast median (p50)")
        if not observed.dropna().empty:  # Bridge last observation to the first forecast day.
            last = observed.dropna().index[-1]
            ax.plot([last, predicted.index[0]], [observed[last], predicted["p50"].iloc[0]],
                    color=FORECAST_COLOR, linewidth=1, linestyle=":")
    ax.axhline(WHO_24H_PM25, color=GUIDE_COLOR, linewidth=1.2, linestyle="--",
               label=f"WHO 24-h guideline ({WHO_24H_PM25:g} µg/m³)")
    ax.set_ylabel("PM2.5, µg/m³ (daily mean)")
    ax.set_ylim(bottom=0)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(loc="upper left", frameon=False, fontsize=8)
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- chat


def _provider() -> Any:
    """A provider set in session_state wins: tests inject a scripted fake there, so no network is used."""
    if "llm_provider" in st.session_state:
        return st.session_state["llm_provider"]
    from airq.agent import OpenAIChatProvider
    from airq.agent.provider import ProviderConfigError
    from airq.cli import load_env

    load_env()
    try:
        return OpenAIChatProvider.from_env()
    except ProviderConfigError as exc:
        st.session_state["llm_config_error"] = str(exc)
        return None


def guidance_verdict(result: AgentResult) -> str | None:
    """The fixed policy verdict from the guidance tool, not a guess read from the model's text."""
    verdicts = [c.result.get("verdict") for c in result.tool_calls if c.name == GUIDANCE_TOOL and c.ok]
    verdicts = [v for v in verdicts if v]
    return verdicts[-1] if verdicts else None


def _trace(result: AgentResult) -> dict[str, Any]:
    """Only what the UI shows, so stored chat turns stay small and plain."""
    return {
        "status": result.status,
        "llm_calls": result.llm_calls,
        "verdict": guidance_verdict(result),
        "error": result.error,
        "tool_calls": [
            {"name": c.name, "arguments": c.arguments, "ok": c.ok, "error_code": c.error_code, "result": c.result}
            for c in result.tool_calls
        ],
    }


def render_trace(trace: dict[str, Any]) -> None:
    verdict = trace.get("verdict")
    if verdict:
        st.markdown(f"**Guidance verdict:** {VERDICT_LABELS.get(verdict, verdict)}")
    if trace.get("status") != "answered":
        st.caption(f"Status: {trace['status']}" + (f" ({trace['error']})" if trace.get("error") else ""))
    calls = trace.get("tool_calls", [])
    with st.expander(f"Tool calls ({len(calls)}) · LLM calls: {trace.get('llm_calls', 0)}"):
        if not calls:
            st.write("No tools were called.")
        for call in calls:
            state = "ok" if call["ok"] else f"error: {call['error_code']}"
            st.markdown(f"`{call['name']}({call['arguments']})` → {state}")
            st.json(call["result"], expanded=False)


def _history_messages() -> list[dict[str, str]]:
    """Earlier turns as plain text, so follow-ups like "and on Sunday?" keep their context."""
    return [{"role": t["role"], "content": t["content"]} for t in st.session_state["chat"]]


def render_chat(ctx: ToolContext, language: str | None) -> None:
    st.subheader("Ask the assistant")
    st.caption("Ask in Russian, Kazakh or English, e.g. *“Can I run tomorrow morning?”* or *“Можно ли ребёнку гулять в субботу?”*")
    st.session_state.setdefault("chat", [])
    provider = _provider()
    for turn in st.session_state["chat"]:
        with st.chat_message(turn["role"]):
            st.markdown(turn["content"])
            if turn.get("trace"):
                render_trace(turn["trace"])
    if provider is None:
        st.info(
            "The assistant needs an LLM endpoint: set LLM_BASE_URL, LLM_API_KEY and LLM_MODEL "
            "in `.env` (see `.env.example`). The forecast above works without it.\n\n"
            f"Details: {st.session_state.get('llm_config_error', 'not configured')}"
        )
    question = st.chat_input("Your question about Almaty air…", disabled=provider is None)
    if not question:
        return
    history = _history_messages()
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Checking the forecast…"):
            result = run_agent(question, provider, ctx, language=language, history=history)
        trace = _trace(result)
        st.markdown(result.answer)
        render_trace(trace)
    st.session_state["chat"] += [
        {"role": "user", "content": question},
        {"role": "assistant", "content": result.answer, "trace": trace},
    ]


# ---------------------------------------------------------------- page


def _sidebar() -> tuple[str, str | None]:
    with st.sidebar:
        st.header("Settings")
        mode = st.radio("Data source", MODES, index=0, key="mode",
                        help="Demo needs nothing; Live needs `python -m airq fetch` and `python -m airq train`.")
        lang = st.selectbox("Assistant reply language", ("auto", *SUPPORTED_LANGUAGES), index=0, key="lang",
                            help="auto: reply in the language of the question.")
        if st.button("Clear chat"):
            st.session_state["chat"] = []
        st.divider()
        st.markdown("**AQI categories (US EPA)**")
        for category in AQI_COLORS:
            st.markdown(category_badge(category), unsafe_allow_html=True)
    return mode, None if lang == "auto" else lang


def _mode_notice(mode: str, ctx: ToolContext) -> None:
    if mode == DEMO:
        st.warning(
            f"**Demo mode:** synthetic fixture world, not real Almaty data. "
            f"“Today” is fixed at {ctx.today:%A %d %B %Y}."
        )
    elif ctx.unavailable:
        st.error("Live mode is missing inputs:\n\n" + "\n".join(f"- {v}" for v in ctx.unavailable.values()))


def main() -> None:
    st.set_page_config(page_title="Almaty Air", page_icon="🌫️", layout="wide")
    mode, language = _sidebar()
    st.title("🌫️ Almaty Air")
    st.caption("Daily mean PM2.5 forecast for Almaty, today and the next three days, with an assistant that explains it.")
    ctx = get_context(mode)
    _mode_notice(mode, ctx)

    forecast = fetch_forecast(ctx)
    history = fetch_history(ctx)
    st.subheader("Forecast")
    if forecast.get("ok"):
        st.caption(
            f"Based on data until {forecast['based_on_data_until']} · "
            f"model trained until {forecast.get('model_trained_until') or '—'} · {forecast['unit']}"
        )
        render_forecast_cards(forecast)
    else:
        error = forecast.get("error", {})
        st.error(f"Forecast unavailable [{error.get('code')}]: {error.get('message')}")

    st.subheader("Recent history and forecast")
    st.pyplot(forecast_figure(history, forecast), clear_figure=True)
    if not history.get("ok"):
        st.caption(f"History unavailable: {history.get('error', {}).get('message')}")
    st.info(DISCLAIMER)

    st.divider()
    render_chat(ctx, language)


if __name__ == "__main__":
    main()
