from flask import Flask, render_template, request

app = Flask(__name__)

@app.route("/", methods=["GET", "POST"])
def home():
    filename = None

    if request.method == "POST":
        image = request.files["image"]
        filename = image.filename
        print(filename)

    return render_template("index.html", filename=filename)


if __name__ == "__main__":
    app.run(debug=True)