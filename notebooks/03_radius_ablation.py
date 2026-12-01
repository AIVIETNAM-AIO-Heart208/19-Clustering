import marimo

app = marimo.App()


@app.cell
def _():
    import marimo as mo

    mo.md(
        """
        # Ablation bán kính kết nối

        So sánh bán kính riêng của CDC với bán kính chung trên DS2.
        """
    )
    return


if __name__ == "__main__":
    app.run()
