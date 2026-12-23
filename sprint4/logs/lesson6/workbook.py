"""Fill the course template with results from analyze.py and the written conclusions."""
import csv
import json
from pathlib import Path

from openpyxl import load_workbook
from openpyxl.styles import Alignment, Font, PatternFill, Border, Side
from openpyxl.worksheet.page import PageMargins
from openpyxl.utils import get_column_letter
from analyze import LABELS, MODELS, OUT

RESULT = OUT / "rollout_results.xlsx"
NAVY, BLUE, TEAL, INK = "142B48", "25559A", "006A64", "162E48"


def paint(cell, bg, fg=INK, bold=False, size=11, align="left"):
    cell.font = Font(name="Calibri", color=fg, size=size, bold=bold)
    cell.fill = PatternFill("solid", fgColor=bg)
    cell.alignment = Alignment(horizontal=align, vertical="center", wrap_text=True, indent=1 if align=="left" else 0)
    cell.border = Border(bottom=Side(style="thin", color="DEE6F0"))


def band(sheet, row, start, end, value, bg, fg="FFFFFF", size=12, height=28, bold=True):
    sheet.merge_cells(start_row=row, start_column=start, end_row=row, end_column=end)
    c = sheet.cell(row, start)
    c.value = value
    paint(c, bg, fg, bold, size)
    sheet.row_dimensions[row].height = height


def setup(sheet, widths, area, color):
    sheet.sheet_view.showGridLines = False
    sheet.sheet_view.zoomScale = 85
    for i, size in enumerate(widths, 1):
        sheet.column_dimensions[get_column_letter(i)].width = size
    sheet.sheet_properties.pageSetUpPr.fitToPage = True
    sheet.sheet_properties.tabColor = color
    sheet.page_setup.orientation = "landscape"
    sheet.page_setup.paperSize = sheet.PAPERSIZE_A4
    sheet.page_setup.fitToWidth = 1
    sheet.page_setup.fitToHeight = 1
    sheet.print_area = area
    sheet.page_margins = PageMargins(left=.25, right=.25, top=.3, bottom=.3, header=.1, footer=.1)


def main():
    report = json.loads((OUT / "metrics.json").read_text(encoding="utf-8"))
    notes = json.loads((OUT / "conclusions.json").read_text(encoding="utf-8"))
    wb = load_workbook(OUT / "template.xlsx")
    wb.properties.creator = "Practice 3"
    wb.properties.title = "Оценка PandaPickCube · 50 общих начальных условий"
    sheet = wb.active
    sheet.title = "Результаты"
    setup(sheet, [2,16,21,21,17,18,18,43], "B1:H16", BLUE)
    band(sheet, 1, 2, 8, "PandaPickCube     /     50 эпизодов на модель     •     seed 999     •     BC по best.pt", NAVY, size=15, height=36)
    sheet.row_dimensions[2].height = 36
    for cell in sheet[2][1:8]:
        paint(cell, BLUE, "FFFFFF", True, align="center")
    for row, name in enumerate(MODELS, 3):
        data = report["models"][name]
        counts = data["counts"]
        wins = counts["success"]
        if name != "rl_expert":
            sheet[f"E{row}"] = data["best_eval"]
            sheet[f"F{row}"] = data["final_eval"]
            sheet[f"E{row}"].number_format = sheet[f"F{row}"].number_format = "0.000000"
        sheet[f"G{row}"] = f"{wins}/50 ({wins*2}%)"
        sheet[f"H{row}"] = "\n".join(f"{LABELS[k]} — {counts[k]}" for k in LABELS if k!="success" and counts[k]) or "Ошибок нет"
        for col in range(2, 9):
            c = sheet.cell(row,col)
            paint(c, ("F0F6FC" if row%2 else "FAFCFF") if col!=7 else "DDF5EF",
                  TEAL if col==7 else INK, col in (2,7), 11, "left" if col in (2,8) else "center")
        sheet.row_dimensions[row].height = 66
    sheet.row_dimensions[6].height = 8
    for i, (title, answer) in enumerate(notes):
        row = 7+2*i
        band(sheet,row,2,8,title, "E1ECFA", BLUE, height=23)
        band(sheet,row+1,2,8,answer, "F8FAFC", INK, 11, 42, False)
    band(sheet,15,2,8,"Как читать результат", NAVY, height=24)
    band(sheet,16,2,8,"Loss взят из исходных логов TensorBoard. У bc_1k минимум на эпохе 95, у bc_10k на 97. Финал соответствует эпохе 100. Успех требует расстояния до цели меньше 5 см и высоты куба больше 45 см. На втором листе приведены исходы всех 150 запусков.", "F0F6FC", INK, 11, 42, False)
    sheet.freeze_panes = "C3"

    ep = wb.create_sheet("Эпизоды")
    setup(ep,[8,17,32,10,32,10,32,10], "A1:H52",TEAL)
    ep.page_setup.orientation = "portrait"
    ep.page_setup.fitToHeight = 2
    ep.print_title_rows = "1:2"
    band(ep,1,1,8,"Поэпизодная проверка     /     Одинаковые номера строк соответствуют одной расстановке куба и цели",NAVY, size=13,height=32)
    ep.append(["№", "Seed эпизода", "bc_1k", "Шаги", "bc_10k", "Шаги", "RL expert", "Шаги"])
    for c in ep[2]:
        paint(c, BLUE, "FFFFFF", True, align="center")
    ep.row_dimensions[2].height=25
    with (OUT/"episodes.csv").open(encoding="utf-8-sig") as f:
        rows=list(csv.reader(f,delimiter=";"))[1:]
    for row, values in enumerate(rows,3):
        for col, value in enumerate(values,1):
            bg,fg = ("F0F6FC" if row%2 else "FFFFFF"), INK
            if col in (3,5,7):
                bg,fg = ("E3F7EF",TEAL) if value=="success" else ("FFF0E1","924012")
                value=LABELS[value]
            else:
                value=int(value)
            paint(ep.cell(row,col,value),bg,fg,False,10,"center")
        ep.row_dimensions[row].height=29
    ep.auto_filter.ref="A2:H52"
    ep.freeze_panes="C3"
    wb.save(RESULT)
    wb=load_workbook(RESULT, data_only=True)
    for i, name in enumerate(MODELS):
        wins=sum(wb.worksheets[1].cell(r,3+i*2).value=="Успех" for r in range(3,53))
        assert wins==report["models"][name]["counts"]["success"]
        assert wb.active[f"G{3+i}"].value==f"{wins}/50 ({wins*2}%)"
    print(RESULT)


if __name__=="__main__":
    main()
