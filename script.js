function togglePassword(id, button) {
    const input = document.getElementById(id);

    if (input.type === "password") {
        input.type = "text";
        button.textContent = "◉";
    } else {
        input.type = "password";
        button.textContent = "○";
    }
}

const review = document.getElementById("review");
const charCount = document.getElementById("char-count");

if (review && charCount) {
    function updateCharacterCount() {
        charCount.textContent = review.value.length + " / 1000";
    }

    review.addEventListener("input", updateCharacterCount);

    updateCharacterCount();
}

setTimeout(function() {
    const messages = document.querySelectorAll(".flash");

    messages.forEach(function(message) {
        message.style.opacity = "0";
        message.style.transform = "translateX(30px)";
        message.style.transition = "all 0.5s ease";

        setTimeout(function() {
            message.remove();
        }, 500);
    });
}, 4000);
