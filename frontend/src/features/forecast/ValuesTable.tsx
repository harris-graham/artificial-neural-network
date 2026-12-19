import type { ResultEvent } from "../../api/client";
import { fr } from "../../i18n/fr";

export function ValuesTable({ result }: { result: ResultEvent }) {
  return (
    <table>
      <thead>
        <tr>
          <th />
          <th>{fr.actual}</th>
          <th>{fr.predicted}</th>
        </tr>
      </thead>
      <tbody>
        {result.actual.map((actual, index) => (
          <tr key={index}>
            <th scope="row">{fr.step(index + 1)}</th>
            <td>{actual.toFixed(4)}</td>
            <td>{(result.predicted[index] ?? NaN).toFixed(4)}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}
