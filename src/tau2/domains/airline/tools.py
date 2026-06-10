"""Toolkit for the airline reservation system.

Schema-focused version for small local models.

Goals:
- keep Tau2 public tool names and runtime behavior stable;
- keep tool descriptions short and action-oriented;
- avoid union-heavy public schemas such as List[FlightInfo | dict];
- use simple list-of-object inputs for nested arguments while still coercing them
  into the domain models inside each tool.
"""

from copy import deepcopy
from datetime import datetime, timedelta
from typing import List, Optional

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

    def _coerce_flight_infos(self, flights: List[dict]) -> list[FlightInfo]:
        return [
            FlightInfo(**flight) if isinstance(flight, dict) else flight
            for flight in flights
        ]

    def _coerce_passengers(self, passengers: List[dict]) -> list[Passenger]:
        return [
            Passenger(**passenger) if isinstance(passenger, dict) else passenger
            for passenger in passengers
        ]

    def _coerce_payments(self, payment_methods: List[dict]) -> list[Payment]:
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
    # Public tools. Names are kept stable for Tau2 action scoring.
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
    def get_user_details(self, user_id: str) -> User:
        """Get user profile: reservation IDs, saved passengers, membership, and payment methods."""
        return self._get_user(user_id)

    @is_tool(ToolType.READ)
    def get_reservation_details(self, reservation_id: str) -> Reservation:
        """Get one reservation: itinerary, passengers, bags, payment history, cabin, insurance, and status."""
        return self._get_reservation(reservation_id)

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
        """Search nonstop available flights for origin, destination, and date."""
        return self._search_direct_flight(
            date=date, origin=origin, destination=destination
        )

    @is_tool(ToolType.READ)
    def search_onestop_flight(
        self, origin: str, destination: str, date: str
    ) -> list[tuple[DirectFlight, DirectFlight]]:
        """Search available one-stop itineraries for origin, destination, and date."""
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
        """Get status for one flight on one date."""
        return self._get_flight_instance(flight_number, date).status

    @is_tool(ToolType.GENERIC)
    def calculate(self, expression: str) -> str:
        """Calculate arithmetic for prices, fees, refunds, totals, and differences."""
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
        flights: List[dict],
        passengers: List[dict],
        payment_methods: List[dict],
        total_baggages: int,
        nonfree_baggages: int,
        insurance: Insurance,
    ) -> Reservation:
        """Book a reservation. flights use flight_number/date. passengers use profile fields. payment_methods use payment_id/amount."""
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
        """Cancel one reservation and add negative refund payments."""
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
        """Add a compensation certificate to a user's payment methods."""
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
        """Update baggage counts for one reservation and charge newly added nonfree bags."""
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
        flights: List[dict],
        payment_id: str,
    ) -> Reservation:
        """Update cabin or flights. flights is the full new itinerary, each item with flight_number/date."""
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
        self, reservation_id: str, passengers: List[dict]
    ) -> Reservation:
        """Update passenger details. Passenger count must not change."""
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
        """Transfer to a human agent when policy or tools cannot solve the issue."""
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
