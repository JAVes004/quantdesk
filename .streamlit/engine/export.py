"""Excel export, including a 'Hand Check' sheet that recomputes key numbers with live Excel formulas."""
from __future__ import annotations

import io

import numpy as np
import pandas as pd
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter

AMBER = PatternFill("solid", fgColor="F5B942")
GREY = PatternFill("solid", fgColor="EDEDED")
BOLD = Font(bold=True)


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    for c in d.columns:
        if isinstance(d[c].dtype, pd.DatetimeTZDtype):
            d[c] = d[c].dt.tz_localize(None)
    if isinstance(d.index, pd.DatetimeIndex) and d.index.tz is not None:
        d.index = d.index.tz_localize(None)
    return d.replace([np.inf, -np.inf], np.nan)


def _autosize(ws):
    for col in ws.columns:
        width = max((len(str(c.value)) for c in col if c.value is not None), default=8)
        ws.column_dimensions[get_column_letter(col[0].column)].width = min(max(width + 2, 9), 48)


def build_workbook(tables: dict[str, pd.DataFrame], prices: pd.DataFrame, check_ticker: str,
                   python_sharpe: float, rf: float, bs_inputs: dict, bs_python: dict) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xl:
        for name, df in tables.items():
            if df is not None and len(df):
                _clean(df).to_excel(xl, sheet_name=name[:31])
        _clean(prices).to_excel(xl, sheet_name="Prices")
        wb = xl.book
        for ws in wb.worksheets:
            for c in ws[1]:
                c.font = BOLD
            _autosize(ws)

        ws = wb.create_sheet("Hand Check", 0)
        px = prices[check_ticker].dropna()
        ws["A1"], ws["B1"], ws["C1"] = "Date", f"{check_ticker} close", "Daily return"
        for c in ws[1][:3]:
            c.font, c.fill = BOLD, GREY
        for i, (d, p) in enumerate(px.items(), start=2):
            ws.cell(i, 1, d.to_pydatetime().replace(tzinfo=None)).number_format = "yyyy-mm-dd"
            ws.cell(i, 2, float(p))
            if i > 2:
                ws.cell(i, 3, f"=B{i}/B{i-1}-1").number_format = "0.000%"
        last = len(px) + 1
        rng = f"C3:C{last}"
        rows = [
            ("SHARPE RATIO CHECK (historical; rf from active scenario)", None, None),
            ("Mean daily return", f"=AVERAGE({rng})", "0.0000%"),
            ("Annual return  = mean x 252", "=F3*252", "0.00%"),
            ("Daily stdev (sample)", f"=_xlfn.STDEV.S({rng})", "0.0000%"),
            ("Annual volatility = stdev x SQRT(252)", "=F5*SQRT(252)", "0.00%"),
            ("Risk-free rate (input)", rf, "0.00%"),
            ("Sharpe = (return - rf) / vol", "=(F4-F7)/F6", "0.0000"),
            ("Sharpe computed by Python", python_sharpe, "0.0000"),
            ("Difference (should be ~0)", "=F8-F9", "0.000000"),
            (None, None, None),
            ("BLACK-SCHOLES CHECK", None, None),
            ("S  stock price", bs_inputs["S"], "0.00"),
            ("K  strike", bs_inputs["K"], "0.00"),
            ("T  years", bs_inputs["T"], "0.0000"),
            ("r  risk-free", bs_inputs["r"], "0.00%"),
            ("sigma  volatility", bs_inputs["sigma"], "0.00%"),
            ("d1", "=(LN(F13/F14)+(F16+F17^2/2)*F15)/(F17*SQRT(F15))", "0.0000"),
            ("d2 = d1 - sigma*SQRT(T)", "=F18-F17*SQRT(F15)", "0.0000"),
            ("Call = S N(d1) - K e^-rT N(d2)", "=F13*_xlfn.NORM.S.DIST(F18,TRUE)-F14*EXP(-F16*F15)*_xlfn.NORM.S.DIST(F19,TRUE)", "0.0000"),
            ("Put = K e^-rT N(-d2) - S N(-d1)", "=F14*EXP(-F16*F15)*_xlfn.NORM.S.DIST(-F19,TRUE)-F13*_xlfn.NORM.S.DIST(-F18,TRUE)", "0.0000"),
            ("Call delta = N(d1)", "=_xlfn.NORM.S.DIST(F18,TRUE)", "0.0000"),
            ("Python call price", bs_python["call"], "0.0000"),
            ("Python put price", bs_python["put"], "0.0000"),
            ("Call difference (should be ~0)", "=F20-F23", "0.000000"),
            ("Put-call parity: C - P - (S - K e^-rT)", "=F20-F21-(F13-F14*EXP(-F16*F15))", "0.000000"),
        ]
        for i, (label, val, fmt) in enumerate(rows, start=2):
            if label:
                ws.cell(i, 5, label)
            if val is not None:
                c = ws.cell(i, 6, val)
                if fmt:
                    c.number_format = fmt
            if label and val is None:
                ws.cell(i, 5).font, ws.cell(i, 5).fill = BOLD, AMBER
        ws.column_dimensions["A"].width = 12
        ws.column_dimensions["B"].width = 14
        ws.column_dimensions["C"].width = 13
        ws.column_dimensions["E"].width = 44
        ws.column_dimensions["F"].width = 14
    return buf.getvalue()
