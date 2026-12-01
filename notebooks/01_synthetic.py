import marimo

app = marimo.App()


@app.cell
def _():
    import marimo as mo

    mo.md(
        """
        # Tái hiện Hình 1 trên DS1–DS3

        So sánh CDC, K-means, CDP, DBSCAN và LGC trên ba bộ dữ liệu tổng hợp.
        """
    )
    return


if __name__ == "__main__":
    app.run()
