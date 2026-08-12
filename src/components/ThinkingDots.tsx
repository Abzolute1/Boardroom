/** Animated "thinking" dots shown near the bot's name (§4). */
export default function ThinkingDots() {
  return (
    <span className="ml-2 inline-flex items-center gap-1 align-middle">
      <span className="thinking-dot" />
      <span className="thinking-dot" />
      <span className="thinking-dot" />
    </span>
  );
}
