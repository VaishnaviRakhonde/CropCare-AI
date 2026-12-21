
document.addEventListener("DOMContentLoaded", function () {

    const chatWindow = document.getElementById("chatWindow");
    const chatForm = document.getElementById("chatForm");
    const messageInput = document.getElementById("messageInput");
    const sendButton = document.getElementById("sendButton");
    const clearButton = document.getElementById("clearChatButton");
    const chatStatus = document.getElementById("chatStatus");

    if (!chatWindow || !chatForm) {
        return;
    }

    const userLabel = chatWindow.dataset.userLabel;
    const botLabel = chatWindow.dataset.botLabel;

    const errorText = chatWindow.dataset.error;
    const typingText = chatWindow.dataset.typing;

    chatWindow.scrollTop = chatWindow.scrollHeight;

    function addMessage(role, message) {

        const messageBox = document.createElement("div");

        messageBox.className =
            "chat-message " +
            (role === "user" ? "user-message" : "bot-message");

        const label = document.createElement("div");

        label.className = "chat-label";

        label.textContent =
            role === "user" ? userLabel : botLabel;

        const content = document.createElement("div");

        // textContent prevents HTML or script injection.
        content.textContent = message;

        messageBox.appendChild(label);
        messageBox.appendChild(content);

        chatWindow.appendChild(messageBox);

        chatWindow.scrollTop = chatWindow.scrollHeight;

        return messageBox;
    }

    chatForm.addEventListener("submit", async function (event) {

        event.preventDefault();

        const message = messageInput.value.trim();

        if (!message) {
            return;
        }

        if (message.length > 2000) {
            chatStatus.textContent = errorText;
            return;
        }

        addMessage("user", message);

        messageInput.value = "";

        sendButton.disabled = true;
        messageInput.disabled = true;

        chatStatus.textContent = typingText;

        const loadingMessage = addMessage(
            "assistant",
            typingText
        );

        try {

            const response = await fetch("/api/chat", {

                method: "POST",

                headers: {
                    "Content-Type": "application/json"
                },

                body: JSON.stringify({
                    message: message
                })

            });

            const data = await response.json();

            loadingMessage.remove();

            if (!response.ok || !data.success) {

                throw new Error(
                    data.error || errorText
                );

            }

            addMessage("assistant", data.reply);

            chatStatus.textContent = "";

        } catch (error) {

            loadingMessage.remove();

            addMessage(
                "assistant",
                error.message || errorText
            );

            chatStatus.textContent = errorText;

        } finally {

            sendButton.disabled = false;
            messageInput.disabled = false;

            messageInput.focus();

        }

    });

    // Clear the current farmer's saved conversation.
    clearButton.addEventListener("click", async function () {

        if (!confirm(chatWindow.dataset.clear)) {
            return;
        }

        clearButton.disabled = true;

        try {

            const response = await fetch("/chatbot/clear", {

                method: "POST",

                headers: {
                    "Content-Type": "application/json"
                }

            });

            const data = await response.json();

            if (!response.ok || !data.success) {
                throw new Error("Unable to clear chat history.");
            }

            chatWindow.replaceChildren();

            chatStatus.textContent =
                chatWindow.dataset.welcome;

        } catch (error) {

            chatStatus.textContent = error.message;

        } finally {

            clearButton.disabled = false;

        }

    });

    // Enter sends the message; Shift + Enter creates a new line.
    messageInput.addEventListener("keydown", function (event) {

        if (event.key === "Enter" && !event.shiftKey) {

            event.preventDefault();

            chatForm.requestSubmit();

        }

    });

});
