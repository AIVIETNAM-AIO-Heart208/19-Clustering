import marimo

app = marimo.App()


@app.cell
def _():
    import marimo as mo

    mo.md(
        """
        # So sánh hiệu năng trên ORL

        Tái hiện phần so sánh CDC và K-means theo Hình 5d với ACC, NMI và ARI.
        """
    )
    return


if __name__ == "__main__":
    app.run()
