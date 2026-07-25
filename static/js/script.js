/**
 * Student Performance Predictor - Frontend Logic
 * Handles form submission, validation, and result display.
 */

(function () {
    "use strict";

    const form = document.getElementById("predictionForm");
    const predictBtn = document.getElementById("predictBtn");
    const btnText = predictBtn.querySelector(".btn-text");
    const btnLoader = predictBtn.querySelector(".btn-loader");
    const alertBox = document.getElementById("alertBox");
    const resultSection = document.getElementById("resultSection");
    const resultCard = document.getElementById("resultCard");
    const resultIcon = document.getElementById("resultIcon");
    const resultTitle = document.getElementById("resultTitle");
    const progressFill = document.getElementById("progressFill");
    const confidenceText = document.getElementById("confidenceText");
    const probabilitiesDiv = document.getElementById("probabilities");

    const fields = [
        { id: "iq", name: "IQ", min: 70, max: 150 },
        { id: "ssc", name: "SSC_Marks", min: 40, max: 100 },
        { id: "fsc", name: "FSC_Marks", min: 40, max: 100 },
        { id: "cgpa", name: "CGPA", min: 0, max: 4 },
        { id: "comm", name: "Communication_Skills", min: 1, max: 10 },
    ];

    function showAlert(message, type) {
        alertBox.textContent = message;
        alertBox.className = "alert " + type;
    }

    function clearAlert() {
        alertBox.className = "alert hidden";
        alertBox.textContent = "";
    }

    function clearErrors() {
        fields.forEach(function (f) {
            var el = document.getElementById(f.id);
            if (el) el.classList.remove("error");
        });
    }

    function validateFrontend() {
        clearErrors();
        var errors = [];

        fields.forEach(function (f) {
            var el = document.getElementById(f.id);
            var val = el.value.trim();

            if (val === "") {
                errors.push(f.name.replace("_", " ") + " is required.");
                el.classList.add("error");
                return;
            }

            var num = parseFloat(val);
            if (isNaN(num)) {
                errors.push(f.name.replace("_", " ") + " must be a valid number.");
                el.classList.add("error");
                return;
            }

            if (num < 0) {
                errors.push(f.name.replace("_", " ") + " cannot be negative.");
                el.classList.add("error");
                return;
            }

            if (num < f.min || num > f.max) {
                errors.push(
                    f.name.replace("_", " ") + " must be between " + f.min + " and " + f.max + "."
                );
                el.classList.add("error");
            }
        });

        return errors;
    }

    function setLoading(loading) {
        predictBtn.disabled = loading;
        if (loading) {
            btnText.classList.add("hidden");
            btnLoader.classList.remove("hidden");
        } else {
            btnText.classList.remove("hidden");
            btnLoader.classList.add("hidden");
        }
    }

    function showResult(data) {
        var isPlaced = data.prediction === "Placed";

        resultSection.classList.remove("hidden");

        resultIcon.className = "result-icon " + (isPlaced ? "placed" : "not-placed");
        resultIcon.textContent = isPlaced ? "\u2713" : "\u2717";

        resultTitle.className = isPlaced ? "placed" : "not-placed";
        resultTitle.textContent = isPlaced
            ? "\u2705 Likely to be Placed"
            : "\u274C Likely Not to be Placed";

        progressFill.className = "progress-fill " + (isPlaced ? "placed" : "not-placed");
        progressFill.style.width = "0%";
        setTimeout(function () {
            progressFill.style.width = data.confidence + "%";
        }, 100);

        confidenceText.textContent = data.confidence + "%";

        probabilitiesDiv.innerHTML = "";
        if (data.probabilities) {
            Object.keys(data.probabilities).forEach(function (key) {
                var item = document.createElement("div");
                item.className = "prob-item";
                item.innerHTML =
                    '<div class="prob-label">' + key + "</div>" +
                    '<div class="prob-value">' + data.probabilities[key] + "%</div>";
                probabilitiesDiv.appendChild(item);
            });
        }

        resultSection.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }

    form.addEventListener("submit", function (e) {
        e.preventDefault();
        clearAlert();

        var errors = validateFrontend();
        if (errors.length > 0) {
            showAlert(errors.join(" "), "error");
            return;
        }

        var payload = {};
        fields.forEach(function (f) {
            payload[f.name] = parseFloat(document.getElementById(f.id).value.trim());
        });

        setLoading(true);

        fetch("/predict", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload),
        })
            .then(function (res) {
                return res.json().then(function (data) {
                    return { status: res.status, data: data };
                });
            })
            .then(function (result) {
                setLoading(false);
                if (result.data.success) {
                    clearAlert();
                    showResult(result.data);
                } else {
                    showAlert(result.data.error || "Prediction failed.", "error");
                }
            })
            .catch(function (err) {
                setLoading(false);
                showAlert("Network error. Please try again.", "error");
            });
    });
})();
