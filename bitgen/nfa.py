from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast
import xml.etree.ElementTree as ET
import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
import networkx as nx
import re
import sys
from bitarray import bitarray

if TYPE_CHECKING:
    from .inst import BsInst


def _item_count(item: tuple[str, int]) -> int:
    return item[1]


class State:

    def __init__(
        self,
        name: str = "",
        id: int = -1,
        symbol_set: str = "",
        start: int = -1,
        report: list[ET.Element[str]] | None = None,
        loop_body: None = None,
    ) -> None:
        self.name: str = name
        self.id: int = id
        self.symbol_set_expr: str = symbol_set
        self.start: int = start  # 0="start-of-data", 1="all-input"
        self.report: list[ET.Element[str]] = report if report is not None else []
        self.neighbors: list[State] | None = None
        self.previous: list[State] = []
        self.insts: list[BsInst] = []
        self.marker_stream: int | None = None
        self.result_stream: int | None = None

    def is_report(self) -> bool:
        return len(self.report) > 0

    def match(self, symbol: str) -> bool:
        return bool(re.fullmatch(self.symbol_set_expr, symbol))

    def __str__(self) -> str:
        return f"State(name={self.name}, id={self.id}, symbol_set_expr={self.symbol_set_expr}, start={self.start}, report={self.report})"

    def __repr__(self) -> str:
        return f"State(name={self.name}, id={self.id}, symbol_set={self.symbol_set_expr}, start={self.start}, report={self.report})"


class NFA:
    def __init__(self, anml_path: str) -> None:
        self.anml_path: str = anml_path
        self.states: dict[int, State] = {}
        self.state_name_map: dict[str, int] | None = None
        self.state_num: int = 0
        self.edge_num: int = 0

        self.graph: nx.DiGraph[int] | None = None
        self.graph_coo: coo_matrix[np.int_] | None = None
        self.graph_csr: csr_matrix[np.int_] | None = None
        self.symbol_set_map: dict[int, str] = {}
        self.start_active_map: dict[int, int] = {}
        self.always_active_map: dict[int, int] = {}
        self.report_map: dict[int, int] = {}

    def get_state_id(self, state_name: str) -> int:
        if self.state_name_map is None:
            raise ValueError("Please load ANML file first.")
        if state_name not in self.state_name_map:
            self.state_name_map[state_name] = len(self.state_name_map)
        return self.state_name_map[state_name]

    def start_string_to_int(self, start_string: str | None) -> int:
        if start_string == "start-of-data":
            return 0
        elif start_string == "all-input":
            return 1
        elif start_string == "none" or start_string is None:
            return -1
        else:
            raise ValueError("Unknown start string: ", start_string)

    def load_anml(self) -> None:
        tree = ET.parse(self.anml_path)
        network = tree.getroot().find("automata-network")
        assert network is not None
        self.state_num = len(list(network))
        shape = (self.state_num, self.state_num)
        row: list[int] = []  # from
        col: list[int] = []  # to
        self.state_name_map = {}
        for state_elem in network.iter("state-transition-element"):
            state_name = state_elem.get("id")
            assert state_name is not None
            state_id = self.get_state_id(state_name)
            symbol_set = state_elem.get("symbol-set")
            assert symbol_set is not None
            self.symbol_set_map[state_id] = symbol_set
            start_string = state_elem.get("start")  # "start-of-data", "all-input"
            start_int = self.start_string_to_int(start_string)
            if start_int == 0:
                self.start_active_map[state_id] = 1
            elif start_int == 1:
                self.always_active_map[state_id] = 1
            reports = state_elem.findall("report-on-match")
            assert len(reports) <= 1
            for _ in reports:
                # report_code = report.get("reportcode")
                self.report_map[state_id] = 1

            neighbors = state_elem.findall("activate-on-match")
            for neighbor in neighbors:
                neighbor_name = neighbor.get("element")
                assert neighbor_name is not None
                row.append(state_id)
                col.append(self.get_state_id(neighbor_name))
            state_obj = State(state_name, state_id, symbol_set, start_int, reports)
            self.states[state_id] = state_obj
        data = np.ones(len(row), dtype=np.int_)
        self.edge_num = len(row)
        row_arr = np.asarray(row, dtype=np.intp)
        col_arr = np.asarray(col, dtype=np.intp)
        graph_coo: coo_matrix[np.int_] = coo_matrix((data, (row_arr, col_arr)), shape=shape)
        graph_csr: csr_matrix[np.int_] = graph_coo.tocsr()
        self.graph_coo = graph_coo
        self.graph_csr = graph_csr
        self.graph = cast(
            "nx.DiGraph[int]",
            nx.from_scipy_sparse_array(graph_csr, create_using=nx.DiGraph),
        )

    # Translate from Jack Wadden's VASim by chatgpt
    def symbol_set_to_bitarray(self, symbol_set: str) -> bitarray | None:

        def set_range(b: bitarray, start: int, end: int, value: int) -> None:
            for i in range(start, end + 1):
                b[i] = value

        column = bitarray(256)
        if symbol_set == "*":
            column.setall(1)
            return None

        if symbol_set == ".":
            column.setall(1)
            column[ord("\n")] = 0
            return None

        escaped = False
        inverting = False
        range_set = False
        bracket_sem = 0
        brace_sem = 0
        value = 1
        last_char = 0
        range_start = 0

        OPEN_BRACKET = 256

        if symbol_set.startswith("{") and symbol_set.endswith("}"):
            print("CURLY BRACES NOT IMPLEMENTED")
            exit(1)

        index = 0
        while index < len(symbol_set):
            c = symbol_set[index]

            if c == "[":
                if escaped:
                    column[ord(c)] = value
                    if range_set:
                        set_range(column, range_start, ord(c), value)
                        range_set = False
                    last_char = ord(c)
                    escaped = False
                else:
                    last_char = OPEN_BRACKET
                    bracket_sem += 1
            elif c == "]":
                if escaped:
                    column[ord(c)] = value
                    if range_set:
                        set_range(column, range_start, ord(c), value)
                        range_set = False
                    escaped = False
                    last_char = ord(c)
                else:
                    bracket_sem -= 1
            elif c == "\\":
                if escaped:
                    column[ord(c)] = value
                    if range_set:
                        set_range(column, range_start, ord(c), value)
                        range_set = False
                    last_char = ord(c)
                    escaped = False
                else:
                    escaped = True
            elif c in {"n", "r", "t", "a", "b", "f", "v", "'", '"'}:
                char_map = {
                    "n": "\n",
                    "r": "\r",
                    "t": "\t",
                    "a": "\a",
                    "b": "\b",
                    "f": "\f",
                    "v": "\v",
                    "'": "'",
                    '"': '"',
                }
                actual_char = ord(char_map[c]) if escaped else ord(c)
                column[actual_char] = value
                if range_set:
                    set_range(column, range_start, actual_char, value)
                    range_set = False
                last_char = actual_char
                escaped = False
            elif c == "-":
                if escaped or last_char == OPEN_BRACKET:
                    column[ord("-")] = value
                    if range_set:
                        set_range(column, range_start, ord("-"), value)
                        range_set = False
                    escaped = False
                    last_char = ord("-")
                else:
                    range_set = True
                    range_start = last_char
            elif c == "s" and escaped:
                special_chars = ["\n", "\t", "\r", "\x0B", "\x0C", " "]
                for char in special_chars:
                    column[ord(char)] = value
                escaped = False
            elif c == "d" and escaped:
                set_range(column, ord("0"), ord("9"), value)
                escaped = False
            elif c == "w" and escaped:
                column[ord("_")] = value
                set_range(column, ord("0"), ord("9"), value)
                set_range(column, ord("A"), ord("Z"), value)
                set_range(column, ord("a"), ord("z"), value)
                escaped = False
            elif c == "^" and not escaped:
                inverting = True
            elif c == "x" and escaped:
                hex_char = symbol_set[index + 1 : index + 3]
                number = int(hex_char, 16)
                column[number] = value
                if range_set:
                    set_range(column, range_start, number, value)
                    range_set = False
                last_char = number
                index += 2
                escaped = False
            else:
                if escaped:
                    escaped = False
                column[ord(c)] = value
                if range_set:
                    set_range(column, range_start, ord(c), value)
                    range_set = False
                last_char = ord(c)
            index += 1

        if inverting:
            column.invert()

        if bracket_sem != 0 or brace_sem != 0:
            print(f"MALFORMED BRACKETS OR BRACES: {symbol_set}")
            print(f"brackets: {bracket_sem}")
            exit(1)

        return column

    def stats(self) -> None:
        assert self.graph is not None
        graph: Any = self.graph
        print("State number: ", self.state_num)
        print("always-active state number: ", len(self.always_active_map))
        print("start state number: ", len(self.start_active_map))
        print("report state number: ", len(self.report_map))
        print("Edge number: ", self.edge_num)
        connected_components: list[set[int]] = list(nx.weakly_connected_components(graph))
        num_connected_components = len(connected_components)
        print("CC number: ", num_connected_components)
        print(" max CC size: ", max([len(cc) for cc in connected_components]))
        print(" avg CC size: ", np.mean([len(cc) for cc in connected_components]))

        if isinstance(self.graph, nx.DiGraph):
            in_degrees: list[int] = [int(deg) for _, deg in graph.in_degree()]
            out_degrees: list[int] = [int(deg) for _, deg in graph.out_degree()]
            avg_in_degree = sum(in_degrees) / self.state_num
            avg_out_degree = sum(out_degrees) / self.state_num
            max_in_degree = max(in_degrees)
            max_out_degree = max(out_degrees)
            print("Average in-degree: ", avg_in_degree)
            print("Average out-degree: ", avg_out_degree)
            print("Max in-degree: ", max_in_degree)
            print("Max out-degree: ", max_out_degree)

            # Loop
            cycles_list: list[list[int]] = list(nx.simple_cycles(graph))
            selfloop_nodes: list[int] = list(nx.nodes_with_selfloops(graph))
            print("Loop number: ", len(cycles_list))
            print("self loop number: ", len(selfloop_nodes))

            loop_symbol_set_type: dict[str, int] = {}

            selected_self_loop_num = 0
            select_condition = 254
            selected_degree = 0
            selected_degree_2 = 0
            for node in selfloop_nodes:
                symbol_set = self.symbol_set_map[node]
                if symbol_set in loop_symbol_set_type:
                    loop_symbol_set_type[symbol_set] += 1
                else:
                    loop_symbol_set_type[symbol_set] = 1
                symbol_set_bitarray = self.symbol_set_to_bitarray(symbol_set)
                if symbol_set_bitarray and symbol_set_bitarray.count() > select_condition:
                    selected_self_loop_num += 1
                    node_out_degree: int = int(graph.out_degree(node))
                    selected_degree += node_out_degree
                    if node_out_degree == 2:
                        selected_degree_2 += 1
            loop_symbol_set_type = dict(
                sorted(loop_symbol_set_type.items(), key=_item_count, reverse=True)
            )
            print(f"Selected self loop number (bit num > {select_condition}): {selected_self_loop_num}")
            print(
                "Loop symbol set type length: ",
                len(loop_symbol_set_type),
            )
            if selected_self_loop_num > 0:
                print(
                    "Selected self loop degree: ",
                    selected_degree / selected_self_loop_num,
                )
            print(f"Selected self loop degree 2: {selected_degree_2}")

            symbol_set_type: dict[str, int] = {}
            all_nodes: list[int] = list(graph.nodes())
            for node in all_nodes:
                symbol_set = self.symbol_set_map[node]
                if symbol_set in symbol_set_type:
                    symbol_set_type[symbol_set] += 1
                else:
                    symbol_set_type[symbol_set] = 1
            print(f"symbol_set_type length: {len(symbol_set_type)}")
            print(f"symbol_set_type sum: {sum(symbol_set_type.values())}")

            successors_set_dict: dict[tuple[str, frozenset[int]], int] = {}
            sequence_node_num = 0
            for node in all_nodes:
                successors_list: list[int] = list(graph.successors(node))
                successors_set: frozenset[int] = frozenset(successors_list)
                ss = (self.symbol_set_map[node], successors_set)
                if ss in successors_set_dict:
                    successors_set_dict[ss] += 1
                else:
                    successors_set_dict[ss] = 1

                if (node + 1) in successors_list:
                    sequence_node_num += 1

            print(f"successors_set_dict_length: {len(successors_set_dict)}")
            print(f"successors_set_dict_percent: {len(successors_set_dict) / len(all_nodes)}")
            print(f"sequence_node_num: {sequence_node_num}")
            print(f"sequence_node_percent: {sequence_node_num / len(all_nodes)}")
            print(f"sequence_node_percent: {sequence_node_num / len(all_nodes)}", file=sys.stderr)

    def get_always_active_states(self) -> list[State]:
        states: list[State] = []
        for state_id in self.always_active_map.keys():
            states.append(self.states[state_id])
        return states

    def get_start_states(self) -> list[State]:
        states: list[State] = []
        for state_id in self.start_active_map.keys():
            states.append(self.states[state_id])
        return states

    def get_neighbor_states(self, state: State) -> list[State]:
        states: list[State] = []
        if self.graph_csr is not None:
            for neighbor_id in self.graph_csr[state.id].indices:
                states.append(self.states[int(neighbor_id)])
        return states

    def init_neighbor_states(self) -> None:
        for state in self.states.values():
            state.neighbors = self.get_neighbor_states(state)

    def parse(self) -> None:
        self.load_anml()
        self.init_neighbor_states()

    def visualize(self) -> None:
        import matplotlib.pyplot as plt
        if self.state_num > 32:
            print("NFA state number > 32. Ignore NFA visualization.")
            return

        assert self.graph is not None
        graph: Any = self.graph
        pos: Any = nx.spring_layout(graph)
        nx.draw(graph, pos, with_labels=True)
        plt.savefig("graph.png")

    def check_loop_overlapping(self) -> tuple[bool, list[int] | None, list[int] | None]:
        from itertools import combinations
        assert self.graph is not None
        graph: Any = self.graph
        cycles: list[list[int]] = list(nx.simple_cycles(graph))
        for cycle1, cycle2 in combinations(cycles, 2):
            if set(cycle1) & set(cycle2):
                print("Found overlapping loop")
                print("cycle1", cycle1)
                print("cycle2", cycle2)
                # exit(0)
                return True, cycle1, cycle2  # 返回重叠的环
        print("Not Found overlapping loop")
        return False, None, None


if __name__ == "__main__":
    nfa = NFA(
        "/home/tge/workspace/automata-compiler/datasets/AutomataZoo/Snort/benchmarks/anml_remove_or/automata_0.anml"
    )
    nfa.load_anml()
    nfa.stats()
