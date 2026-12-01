import marimo

app = marimo.App()


@app.cell
def _():
    import marimo as mo

    mo.md(
        """
        # Đánh giá trên Palmer Penguins

        Chạy CDC và K-means trên dữ liệu mới rồi đối chiếu với nhãn loài.
        """
    )
    return


if __name__ == "__main__":
    app.run()
