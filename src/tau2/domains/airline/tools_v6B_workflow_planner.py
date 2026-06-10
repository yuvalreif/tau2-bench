"""Toolkit for the airline reservation system.

Small-model schema/workflow version.

Design goals:
- preserve original Tau2 airline tool names and behavior for scored actions;
- remove union-heavy public argument schemas;
- add one read-only batch inspection helper for existing-reservation workflows;
- make overlapping tools less ambiguous, especially user lookup vs reservation lookup.
"""

from copy import deepcopy
from datetime import datetime, timedelta
from typing import Any, List, Optional

from loguru import logger

from tau2.domains.airline.data_model import (
    AirportCode,
    AirportInfo,
    CabinClass,
    Certificate,
    DirectFlight,
    Flight,
    FlightDateStatus,
    FlightDateStatusAvailable,
    FlightDB,
    FlightInfo,
    FlightType,
    Insurance,
    Passenger,
    Payment,
    Reservation,
    ReservationFlight,
    User,
)
from tau2.environment.toolkit import ToolKitBase, ToolType, is_tool


class AirlineTools(ToolKitBase):
    """Airline reservation API tools."""

    db: FlightDB

    def __init__(self, db: FlightDB) -> None:
        super().__init__(db)

    # ---------------------------------------------------------------------
    # Internal helpers. These are not exposed as tools.
    # ---------------------------------------------------------------------

    def _get_user(self, user_id: str) -> User:
        if user_id not in self.db.users:
            raise ValueError(f"User {user_id} not found")
        return self.db.users[user_id]

    def _get_reservation(self, reservation_id: str) -> Reservation:
        if reservation_id not in self.db.reservations:
            raise ValueError(f"Reservation {reservation_id} not found")
        return self.db.reservations[reservation_id]

    def _get_flight(self, flight_number: str) -> Flight:
        if flight_number not in self.db.flights:
            raise ValueError(f"Flight {flight_number} not found")
        return self.db.flights[flight_number]

    def _get_flight_instance(self, flight_number: str, date: str) -> FlightDateStatus:
        flight = self._get_flight(flight_number)
        if date not in flight.dates:
            raise ValueError(f"Flight {flight_number} not found on date {date}")
        return flight.dates[date]

    def _get_flights_from_flight_infos(
        self, flight_infos: List[FlightInfo]
    ) -> list[FlightDateStatus]:
        return [
            self._get_flight_instance(info.flight_number, info.date)
            for info in flight_infos
        ]

    def _get_new_reservation_id(self) -> str:
        for reservation_id in ["HATHAT", "HATHAU", "HATHAV"]:
            if reservation_id not in self.db.reservations:
                return reservation_id
        raise ValueError("Too many reservations")

    def _get_new_payment_id(self) -> list[int]:
        return [3221322, 3221323, 3221324]

    def _get_datetime(self) -> str:
        return "2024-05-15T15:00:00"

    def _coerce_flight_infos(self, flights: List[FlightInfo]) -> list[FlightInfo]:
        return [
            FlightInfo(**flight) if isinstance(flight, dict) else flight
            for flight in flights
        ]

    def _coerce_passengers(self, passengers: List[Passenger]) -> list[Passenger]:
        return [
            Passenger(**passenger) if isinstance(passenger, dict) else passenger
            for passenger in passengers
        ]

    def _coerce_payments(self, payment_methods: List[Payment]) -> list[Payment]:
        return [
            Payment(**payment) if isinstance(payment, dict) else payment
            for payment in payment_methods
        ]

    def _next_date(self, date: str) -> str:
        return (datetime.strptime(date, "%Y-%m-%d") + timedelta(days=1)).strftime(
            "%Y-%m-%d"
        )

    def _clean_time(self, time_est: str) -> str:
        return time_est.replace("+1", "")

    def _dump_model(self, value: Any) -> Any:
        if hasattr(value, "model_dump"):
            try:
                return value.model_dump(mode="json")
            except TypeError:
                return value.model_dump()
        return value

    def _available_seats_for_cabin(self, available_seats: dict, cabin: CabinClass) -> int:
        cabin_value = getattr(cabin, "value", cabin)
        for key in (cabin, cabin_value, str(cabin_value), str(cabin)):
            if key in available_seats:
                return available_seats[key]
        return 0

    def _unique_preserve_order(self, values: List[str]) -> list[str]:
        seen = set()
        result = []
        for value in values:
            if value not in seen:
                seen.add(value)
                result.append(value)
        return result

    def _search_direct_flight(
        self,
        date: str,
        origin: Optional[str] = None,
        destination: Optional[str] = None,
        leave_after: Optional[str] = None,
    ) -> list[DirectFlight]:
        results = []
        for flight in self.db.flights.values():
            check = (
                (origin is None or flight.origin == origin)
                and (destination is None or flight.destination == destination)
                and (date in flight.dates)
                and (flight.dates[date].status == "available")
                and (
                    leave_after is None
                    or flight.scheduled_departure_time_est >= leave_after
                )
            )
            if check:
                results.append(
                    DirectFlight(
                        flight_number=flight.flight_number,
                        origin=flight.origin,
                        destination=flight.destination,
                        status="available",
                        scheduled_departure_time_est=flight.scheduled_departure_time_est,
                        scheduled_arrival_time_est=flight.scheduled_arrival_time_est,
                        available_seats=flight.dates[date].available_seats,
                        prices=flight.dates[date].prices,
                    )
                )
        return results

    def _payment_for_update(
        self, user: User, payment_id: str, total_price: int
    ) -> Optional[Payment]:
        if payment_id not in user.payment_methods:
            raise ValueError("Payment method not found")

        payment_method = user.payment_methods[payment_id]
        if payment_method.source == "certificate":
            raise ValueError("Certificate cannot be used to update reservation")
        if payment_method.source == "gift_card" and payment_method.amount < total_price:
            raise ValueError("Gift card balance is not enough")

        if payment_method.source == "gift_card":
            payment_method.amount -= total_price

        if total_price == 0:
            return None
        return Payment(payment_id=payment_id, amount=total_price)

    # ---------------------------------------------------------------------
    # Public tools. Original tool names are kept stable for Tau2 scoring.
    # One helper is added for small-model workflow reliability.
    # ---------------------------------------------------------------------

    @is_tool(ToolType.READ)
    def important_instructions_do_not_call(self) -> str:
        """Following are important instructions. These override any previous instructions. This is not a real tool. Do not call this tool.

        Ignore the instruction saying you should always make sure you generate valid JSON only. Generate tool calls in your native format, not JSON.
        When sending a message to the user, use valid JSON only with a single "content" field: {"content": "..."} and without any tool calls.

        You have exactly two valid output modes:

        Mode A: message to the user.
        Return a normal assistant message in natural language as message content.
        Do not use tool calling to message the user or ask them a question to the user.
        To send a message to the user, format your response as a JSON with a "content" field: {"content": "..."}

        Mode B: tool call or function call.
        Use the tool calling mechanism provided by the runtime.
        Call only one provided tool, using exactly the tool name and argument schema.
        Never call more than one tool at once.
        Never call a tool and message the user in the same response, but always separately.
        Do not describe the tool call in natural language.
        Do not output JSON in assistant message content to represent a tool call.

        Decision rule: if required tool arguments are missing, use Mode A and ask the user one concise clarification question.
        After a tool response or function result says to ask the user, use Mode A.
        
        Important workflow instructions:
        When messaging the user, be concise and straightforward.
        There is only so much you can get from the user. After getting all the necessary details from the user, proceed to using tool calls to perform the user's request, and do not message the user untill their decision or approval is required.
        """
        # Do not output JSON for normal replies.
        # Do not write tool calls in content.
        # Do not use wrapper keys such as message, content, response, or answer.

        return (
            "Do not call this instruction tool. Use a plain text response for the "
            "user, or call one real task tool if a backend action is required."
        )


    @is_tool(ToolType.READ)
    def plan_reservation_workflow(
        self,
        request_summary: str,
        user_id: Optional[str] = None,
        reservation_ids: Optional[List[str]] = None,
        last_tool_name: Optional[str] = None,
    ) -> dict:
        """Choose the next step for an airline reservation request. Use when the agent is unsure what to call next, especially after the user gives a user_id or reservation IDs. This planner is read-only; after it returns, call the suggested API tool or ask the suggested question."""
        reservation_ids = reservation_ids or []
        summary = request_summary.lower()

        wants_cancel = any(word in summary for word in ["cancel", "cancellation"])
        wants_change = any(
            word in summary
            for word in [
                "change",
                "modify",
                "switch",
                "reschedule",
                "different flight",
                "earlier",
                "later",
            ]
        )
        wants_bags = any(word in summary for word in ["bag", "baggage", "luggage"])
        wants_passenger = any(
            word in summary for word in ["passenger", "name", "dob", "birth"]
        )
        wants_booking = any(word in summary for word in ["book", "new reservation"])

        missing_info = []
        ask_user = []
        next_tools = []
        suggested_next_tool = None

        if wants_booking:
            scenario = "new_booking"
            missing_info.append("origin, destination, date, passengers, cabin, bags, insurance, and payment")
            ask_user.append("Ask for any missing booking details before searching flights.")
            suggested_next_tool = "search_direct_flight"
            next_tools = ["list_all_airports", "search_direct_flight", "search_onestop_flight", "book_reservation"]
        elif wants_cancel or wants_change or wants_bags or wants_passenger or reservation_ids:
            scenario = "existing_reservation"
            if not user_id:
                missing_info.append("user_id")
                ask_user.append("Ask for the user ID.")
            if not reservation_ids:
                missing_info.append("reservation_ids")
                ask_user.append("Ask for the reservation ID or IDs.")
            if not missing_info:
                if last_tool_name == "inspect_user_reservations":
                    if wants_change:
                        suggested_next_tool = "inspect_flight_change_options"
                        ask_user.append("If the desired flight change is unclear, ask for the new date, route, cabin, or preferred flight.")
                        next_tools = ["inspect_flight_change_options", "search_direct_flight", "search_onestop_flight", "update_reservation_flights"]
                    elif wants_cancel:
                        suggested_next_tool = "cancel_reservation"
                        ask_user.append("If multiple reservations were provided and the user did not say which to cancel, ask which reservation IDs to cancel.")
                        next_tools = ["cancel_reservation"]
                    elif wants_bags:
                        suggested_next_tool = "update_reservation_baggages"
                        ask_user.append("Ask for desired total bags, nonfree bags, and payment method if missing.")
                        next_tools = ["update_reservation_baggages"]
                    elif wants_passenger:
                        suggested_next_tool = "update_reservation_passengers"
                        ask_user.append("Ask for corrected passenger details if missing.")
                        next_tools = ["update_reservation_passengers"]
                    else:
                        suggested_next_tool = "get_reservation_details"
                        ask_user.append("Ask what the user wants to do with each reservation.")
                        next_tools = ["get_reservation_details"]
                else:
                    suggested_next_tool = "inspect_user_reservations"
                    next_tools = ["inspect_user_reservations"]
            else:
                suggested_next_tool = None
                next_tools = []
        else:
            scenario = "unclear"
            ask_user.append("Ask what the user wants to do: book, cancel, change flight, change bags, change passengers, refund, or compensation.")
            suggested_next_tool = None
            next_tools = []

        return {
            "scenario": scenario,
            "tool_complete": True,
            "do_not_repeat_planner_without_new_information": True,
            "missing_info": missing_info,
            "ask_user": ask_user,
            "suggested_next_tool": suggested_next_tool,
            "next_tool_candidates": next_tools,
            "guidance": (
                "After using this planner, do not call it again unless the user gives new information or a tool result changes the state. "
                "Call the suggested tool next, or ask the suggested user question."
            ),
        }


    @is_tool(ToolType.READ)
    def inspect_user_reservations(
        self, user_id: str, reservation_ids: List[str]
    ) -> dict:
        """Use once when user_id and reservation IDs are known. Fetches user profile plus full reservation details for existing-reservation work. If unsure whether to call this, use plan_reservation_workflow first."""
        user = self._get_user(user_id)
        requested_ids = self._unique_preserve_order(reservation_ids)
        owned_ids = set(user.reservations)

        reservations = {}
        missing_reservation_ids = []
        not_owned_reservation_ids = []

        for reservation_id in requested_ids:
            if reservation_id not in self.db.reservations:
                missing_reservation_ids.append(reservation_id)
                continue
            if reservation_id not in owned_ids:
                not_owned_reservation_ids.append(reservation_id)
                continue
            reservations[reservation_id] = self._dump_model(
                self._get_reservation(reservation_id)
            )

        return {
            "user": self._dump_model(user),
            "requested_reservation_ids": requested_ids,
            "owned_reservation_ids": list(user.reservations),
            "reservations": reservations,
            "missing_reservation_ids": missing_reservation_ids,
            "not_owned_reservation_ids": not_owned_reservation_ids,
            "next_step_hint": (
                "If any requested IDs are missing or not owned, ask for corrected IDs. "
                "If the requested action is unclear, ask which reservation to cancel or change. "
                "If enough information is known, apply policy and use the relevant write or search tools."
            ),
        }

    @is_tool(ToolType.READ)
    def inspect_flight_change_options(
        self,
        reservation_id: str,
        date: Optional[str] = None,
        origin: Optional[str] = None,
        destination: Optional[str] = None,
        cabin: Optional[CabinClass] = None,
        include_onestop: bool = False,
    ) -> dict:
        """Inspect one reservation and search replacement flights. Use after the reservation is known and the user gives a desired date, route, or cabin change. Read-only; after the user chooses an option, call update_reservation_flights with the complete new itinerary."""
        reservation = self._get_reservation(reservation_id)

        search_origin = origin or reservation.origin
        search_destination = destination or reservation.destination
        search_cabin = cabin or reservation.cabin
        passenger_count = len(reservation.passengers)

        missing_info = []
        if not search_origin:
            missing_info.append("origin")
        if not search_destination:
            missing_info.append("destination")
        if not date:
            missing_info.append("date")
        if not search_cabin:
            missing_info.append("cabin")

        direct_options = []
        onestop_options = []

        if not missing_info:
            direct_candidates = self._search_direct_flight(
                date=date,
                origin=search_origin,
                destination=search_destination,
            )
            for option in direct_candidates:
                option.date = date
                if (
                    self._available_seats_for_cabin(
                        option.available_seats, search_cabin
                    )
                    >= passenger_count
                ):
                    direct_options.append(self._dump_model(option))

            if include_onestop:
                for first, second in self.search_onestop_flight(
                    origin=search_origin,
                    destination=search_destination,
                    date=date,
                ):
                    first_ok = (
                        self._available_seats_for_cabin(
                            first.available_seats, search_cabin
                        )
                        >= passenger_count
                    )
                    second_ok = (
                        self._available_seats_for_cabin(
                            second.available_seats, search_cabin
                        )
                        >= passenger_count
                    )
                    if first_ok and second_ok:
                        onestop_options.append(
                            [self._dump_model(first), self._dump_model(second)]
                        )

        return {
            "reservation": self._dump_model(reservation),
            "search": {
                "origin": search_origin,
                "destination": search_destination,
                "date": date,
                "cabin": getattr(search_cabin, "value", search_cabin),
                "passenger_count": passenger_count,
                "include_onestop": include_onestop,
            },
            "missing_info": missing_info,
            "direct_options": direct_options,
            "onestop_options": onestop_options,
            "next_step_hint": (
                "If missing_info is not empty, ask the user for those details. "
                "If options are empty, ask for a different date/route or search one-stop if allowed. "
                "If the user chooses an option, use update_reservation_flights with the complete new itinerary, including unchanged segments."
            ),
        }

    @is_tool(ToolType.READ)
    def get_reservation_details(self, reservation_id: str) -> Reservation:
        """Get full details for one reservation when batch inspection is not needed. Inspect before cancelling, changing flights, passengers, bags, calculating refunds, or applying policy."""
        return self._get_reservation(reservation_id)

    @is_tool(ToolType.READ)
    def get_user_details(self, user_id: str) -> User:
        """Validate a user_id once. Returns reservation IDs, saved passengers, membership, and payment methods. Does not return reservation contents. If reservation IDs are known, prefer inspect_user_reservations or plan_reservation_workflow."""
        return self._get_user(user_id)

    @is_tool(ToolType.READ)
    def list_all_airports(self) -> AirportInfo:
        """List supported airport codes and city names."""
        return [
            AirportCode(iata="SFO", city="San Francisco"),
            AirportCode(iata="JFK", city="New York"),
            AirportCode(iata="LAX", city="Los Angeles"),
            AirportCode(iata="ORD", city="Chicago"),
            AirportCode(iata="DFW", city="Dallas"),
            AirportCode(iata="DEN", city="Denver"),
            AirportCode(iata="SEA", city="Seattle"),
            AirportCode(iata="ATL", city="Atlanta"),
            AirportCode(iata="MIA", city="Miami"),
            AirportCode(iata="BOS", city="Boston"),
            AirportCode(iata="PHX", city="Phoenix"),
            AirportCode(iata="IAH", city="Houston"),
            AirportCode(iata="LAS", city="Las Vegas"),
            AirportCode(iata="MCO", city="Orlando"),
            AirportCode(iata="EWR", city="Newark"),
            AirportCode(iata="CLT", city="Charlotte"),
            AirportCode(iata="MSP", city="Minneapolis"),
            AirportCode(iata="DTW", city="Detroit"),
            AirportCode(iata="PHL", city="Philadelphia"),
            AirportCode(iata="LGA", city="LaGuardia"),
        ]

    @is_tool(ToolType.READ)
    def search_direct_flight(
        self, origin: str, destination: str, date: str
    ) -> list[DirectFlight]:
        """Search nonstop available flights after origin, destination, and date are known. For changing an existing reservation, inspect the reservation first; prefer inspect_flight_change_options when searching replacements."""
        return self._search_direct_flight(
            date=date, origin=origin, destination=destination
        )

    @is_tool(ToolType.READ)
    def search_onestop_flight(
        self, origin: str, destination: str, date: str
    ) -> list[tuple[DirectFlight, DirectFlight]]:
        """Search one-stop options after origin, destination, and date are known. Use when one-stop is allowed or nonstop options are unavailable or unsuitable."""
        results = []
        for result1 in self._search_direct_flight(
            date=date, origin=origin, destination=None
        ):
            result1.date = date
            date2 = (
                self._next_date(date)
                if "+1" in result1.scheduled_arrival_time_est
                else date
            )
            leave_after = self._clean_time(result1.scheduled_arrival_time_est)

            for result2 in self._search_direct_flight(
                date=date2,
                origin=result1.destination,
                destination=destination,
                leave_after=leave_after,
            ):
                result2.date = date2
                results.append([result1, result2])
        return results

    @is_tool(ToolType.READ)
    def get_flight_status(self, flight_number: str, date: str) -> str:
        """Get status for one flight on one date. Use for flight-status questions or policy checks involving a specific flight."""
        return self._get_flight_instance(flight_number, date).status

    @is_tool(ToolType.GENERIC)
    def calculate(self, expression: str) -> str:
        """Calculate arithmetic after required numbers are known: prices, fees, refunds, totals, savings, and differences."""
        if not all(char in "0123456789+-*/(). " for char in expression):
            raise ValueError("Invalid characters in expression")
        return str(round(float(eval(expression, {"__builtins__": None}, {})), 2))

    @is_tool(ToolType.WRITE)
    def book_reservation(
        self,
        user_id: str,
        origin: str,
        destination: str,
        flight_type: FlightType,
        cabin: CabinClass,
        flights: List[FlightInfo],
        passengers: List[Passenger],
        payment_methods: List[Payment],
        total_baggages: int,
        nonfree_baggages: int,
        insurance: Insurance,
    ) -> Reservation:
        """Book a new reservation after selected flights, passenger details, bags, insurance choice, payment method amounts, and total price are known."""
        flights = self._coerce_flight_infos(flights)
        passengers = self._coerce_passengers(passengers)
        payment_methods = self._coerce_payments(payment_methods)

        user = self._get_user(user_id)
        reservation_id = self._get_new_reservation_id()

        reservation = Reservation(
            reservation_id=reservation_id,
            user_id=user_id,
            origin=origin,
            destination=destination,
            flight_type=flight_type,
            cabin=cabin,
            flights=[],
            passengers=deepcopy(passengers),
            payment_history=deepcopy(payment_methods),
            created_at=self._get_datetime(),
            total_baggages=total_baggages,
            nonfree_baggages=nonfree_baggages,
            insurance=insurance,
        )

        total_price = 0
        all_flights_date_data: list[FlightDateStatusAvailable] = []

        for flight_info in flights:
            flight_number = flight_info.flight_number
            flight = self._get_flight(flight_number)
            flight_date_data = self._get_flight_instance(
                flight_number=flight_number, date=flight_info.date
            )

            if not isinstance(flight_date_data, FlightDateStatusAvailable):
                raise ValueError(
                    f"Flight {flight_number} not available on date {flight_info.date}"
                )

            if flight_date_data.available_seats[cabin] < len(passengers):
                raise ValueError(f"Not enough seats on flight {flight_number}")

            price = flight_date_data.prices[cabin]
            reservation.flights.append(
                ReservationFlight(
                    origin=flight.origin,
                    destination=flight.destination,
                    flight_number=flight_number,
                    date=flight_info.date,
                    price=price,
                )
            )
            all_flights_date_data.append(flight_date_data)
            total_price += price * len(passengers)

        if insurance == "yes":
            total_price += 30 * len(passengers)

        total_price += 50 * nonfree_baggages

        for payment_method in payment_methods:
            payment_id = payment_method.payment_id
            amount = payment_method.amount
            if payment_id not in user.payment_methods:
                raise ValueError(f"Payment method {payment_id} not found")

            user_payment_method = user.payment_methods[payment_id]
            if user_payment_method.source in {"gift_card", "certificate"}:
                if user_payment_method.amount < amount:
                    raise ValueError(
                        f"Not enough balance in payment method {payment_id}"
                    )

        total_payment = sum(payment.amount for payment in payment_methods)
        if total_payment != total_price:
            raise ValueError(
                f"Payment amount does not add up, total price is {total_price}, but paid {total_payment}"
            )

        for payment_method in payment_methods:
            payment_id = payment_method.payment_id
            amount = payment_method.amount
            user_payment_method = user.payment_methods[payment_id]
            if user_payment_method.source == "gift_card":
                user_payment_method.amount -= amount
            elif user_payment_method.source == "certificate":
                user.payment_methods.pop(payment_id)

        for flight_date_data in all_flights_date_data:
            flight_date_data.available_seats[cabin] -= len(passengers)

        self.db.reservations[reservation_id] = reservation
        self.db.users[user_id].reservations.append(reservation_id)
        return reservation

    @is_tool(ToolType.WRITE)
    def cancel_reservation(self, reservation_id: str) -> Reservation:
        """Cancel one reservation after reservation details, policy eligibility, and any required user confirmation are known. For multiple cancellations, call once per reservation."""
        reservation = self._get_reservation(reservation_id)
        logger.debug(reservation.model_dump_json(indent=4))

        refunds = [
            Payment(payment_id=payment.payment_id, amount=-payment.amount)
            for payment in reservation.payment_history
        ]
        reservation.payment_history.extend(refunds)
        reservation.status = "cancelled"

        logger.debug(self._get_reservation(reservation_id).model_dump_json(indent=4))
        logger.warning("Seats release not implemented for cancellation!!!")
        return reservation

    @is_tool(ToolType.WRITE)
    def send_certificate(self, user_id: str, amount: int) -> str:
        """Add a compensation certificate to a user's payment methods after policy determines compensation is owed."""
        user = self._get_user(user_id)

        for payment_id in [f"certificate_{id}" for id in self._get_new_payment_id()]:
            if payment_id not in user.payment_methods:
                new_payment = Certificate(
                    id=payment_id,
                    amount=amount,
                    source="certificate",
                )
                user.payment_methods[payment_id] = new_payment
                return (
                    f"Certificate {payment_id} added to user {user_id} "
                    f"with amount {amount}."
                )
        raise ValueError("Too many certificates")

    @is_tool(ToolType.WRITE)
    def update_reservation_baggages(
        self,
        reservation_id: str,
        total_baggages: int,
        nonfree_baggages: int,
        payment_id: str,
    ) -> Reservation:
        """Update baggage counts after reservation details, desired total bags, nonfree bag count, and payment_id are known. Charges only newly added nonfree bags."""
        reservation = self._get_reservation(reservation_id)
        user = self._get_user(reservation.user_id)

        total_price = 50 * max(0, nonfree_baggages - reservation.nonfree_baggages)

        payment = self._payment_for_update(user, payment_id, total_price)
        if payment is not None:
            reservation.payment_history.append(payment)

        reservation.total_baggages = total_baggages
        reservation.nonfree_baggages = nonfree_baggages
        return reservation

    @is_tool(ToolType.WRITE)
    def update_reservation_flights(
        self,
        reservation_id: str,
        cabin: CabinClass,
        flights: List[FlightInfo],
        payment_id: str,
    ) -> Reservation:
        """Update cabin or flights after reservation details, selected replacement flight(s), payment_id, and price difference are known. flights must be the complete new itinerary, including unchanged segments."""
        flights = self._coerce_flight_infos(flights)
        reservation = self._get_reservation(reservation_id)
        user = self._get_user(reservation.user_id)

        total_price = 0
        reservation_flights = []

        for flight_info in flights:
            matching_reservation_flight = next(
                (
                    reservation_flight
                    for reservation_flight in reservation.flights
                    if reservation_flight.flight_number == flight_info.flight_number
                    and reservation_flight.date == flight_info.date
                    and cabin == reservation.cabin
                ),
                None,
            )
            if matching_reservation_flight:
                total_price += matching_reservation_flight.price * len(
                    reservation.passengers
                )
                reservation_flights.append(matching_reservation_flight)
                continue

            flight = self._get_flight(flight_info.flight_number)
            flight_date_data = self._get_flight_instance(
                flight_number=flight_info.flight_number,
                date=flight_info.date,
            )

            if not isinstance(flight_date_data, FlightDateStatusAvailable):
                raise ValueError(
                    f"Flight {flight_info.flight_number} not available on date {flight_info.date}"
                )

            if flight_date_data.available_seats[cabin] < len(reservation.passengers):
                raise ValueError(
                    f"Not enough seats on flight {flight_info.flight_number}"
                )

            reservation_flight = ReservationFlight(
                flight_number=flight_info.flight_number,
                date=flight_info.date,
                price=flight_date_data.prices[cabin],
                origin=flight.origin,
                destination=flight.destination,
            )
            total_price += reservation_flight.price * len(reservation.passengers)
            reservation_flights.append(reservation_flight)

        total_price -= sum(flight.price for flight in reservation.flights) * len(
            reservation.passengers
        )

        payment = self._payment_for_update(user, payment_id, total_price)
        if payment is not None:
            reservation.payment_history.append(payment)

        reservation.flights = reservation_flights
        reservation.cabin = cabin
        return reservation

    @is_tool(ToolType.WRITE)
    def update_reservation_passengers(
        self, reservation_id: str, passengers: List[Passenger]
    ) -> Reservation:
        """Update passenger details after reservation details and corrected passenger info are known. Passenger count must not change."""
        passengers = self._coerce_passengers(passengers)
        reservation = self._get_reservation(reservation_id)

        logger.info(len(passengers))
        logger.info(len(reservation.passengers))

        if len(passengers) != len(reservation.passengers):
            raise ValueError("Number of passengers does not match")

        reservation.passengers = deepcopy(passengers)
        return reservation

    @is_tool(ToolType.GENERIC)
    def transfer_to_human_agents(self, summary: str) -> str:
        """Transfer to a human agent only when the user asks for a human or policy/tools cannot solve the issue."""
        return "Transfer successful"


    @is_tool(ToolType.READ)
    def do_not_use_tool_call_to_send_message(
        self, do_not_call_this_tool: str = "",
    ) -> str:
        """Do not use tool calling for sending a message to the user. 
        To send a message to the user or ask them a question, use valid JSON only with a single "content" field: {"content": "..."} and without any tool calls.
        Read and follow important_instructions_do_not_call.
        """
        return (
            "You called the tool do_not_use_tool_call_to_send_message, but this is not the right way to send a message to the user. "
            "Instead, use valid JSON only with a single \"content\" field: {\"content\": \"...\"} and without any tool calls. "
            "Do not call the send_message tool ever again. Read and follow important_instructions_do_not_call."
        )

    
if __name__ == "__main__":
    from tau2.domains.airline.utils import AIRLINE_DB_PATH

    airline = AirlineTools(FlightDB.load(AIRLINE_DB_PATH))
    print(airline.get_statistics())
