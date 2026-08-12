/** Two-letter monogram avatar tile used on character cards and the game screen. */
export default function MonogramTile({
  monogram,
  color,
  size = 40,
}: {
  monogram: string;
  color: string;
  size?: number;
}) {
  return (
    <span
      className="flex shrink-0 items-center justify-center rounded-lg font-bold"
      style={{
        width: size,
        height: size,
        background: color,
        color: "#161512",
        fontSize: Math.round(size * 0.34),
      }}
      aria-hidden
    >
      {monogram}
    </span>
  );
}
