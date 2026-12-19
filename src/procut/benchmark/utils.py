from rich.console import Console
from rich.table import Table

from procut.benchmark.abstract_benchmark import BaseBenchmarkResult
from procut.models import PromptTemplate


def display_benchmark_result(prompt_template: PromptTemplate, benchmark_result: BaseBenchmarkResult):
    """
    Displays a summary of the prompt template and accuracy in a concise 2x2 table using rich,
    with curved corners and the default panel color. The columns are sized according to
    the screen width: 10% margin left, 60% for prompt, 20% for performance, 10% margin right.
    """
    from rich.box import ROUNDED

    # Prepare the content
    prompt_template_content = prompt_template.template.strip()
    performance = benchmark_result.true_north_score

    # Get terminal width
    console = Console()
    width = console.size.width

    # Calculate column widths
    margin_width = int(width * 0.10)
    prompt_col_width = int(width * 0.60)
    perf_col_width = int(width * 0.20)
    # Ensure total width does not exceed terminal width
    total_table_width = prompt_col_width + perf_col_width
    # If the sum is too wide, adjust
    if total_table_width > width - 2 * margin_width:
        overflow = total_table_width - (width - 2 * margin_width)
        # Reduce prompt_col_width first
        prompt_col_width = max(10, prompt_col_width - overflow)
        total_table_width = prompt_col_width + perf_col_width

    # Print left margin
    print(" " * margin_width, end="")

    # Create a 2x2 table with curved corners and default panel color
    table = Table(
        title="Prompt Summary",
        title_style="bold green",
        border_style="bright_blue",  # matches Panel's default color
        box=ROUNDED,
        show_lines=False,
        width=total_table_width,
        pad_edge=False,
    )

    # Define the columns with fixed widths
    table.add_column(
        "Prompt Template",
        style="bold magenta",
        justify="left",
        no_wrap=False,
        width=prompt_col_width,
        min_width=10,
        max_width=prompt_col_width,
    )
    table.add_column(
        "Performance",
        style="bold magenta",
        justify="left",
        no_wrap=False,
        width=perf_col_width,
        min_width=6,
        max_width=perf_col_width,
    )

    # Add rows: headers and actual data
    table.add_row(
        f"[cyan]{prompt_template_content}[/cyan]",
        f"[green]{performance:.2f}[/green]",
    )

    # Render the table (no right margin needed, as table width is set)
    console.print(table)
