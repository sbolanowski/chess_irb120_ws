MODULE ChessTCP

    ! =========================================================
    ! CONFIGURATION
    ! =========================================================

    CONST num SQUARE_DIST := 43;
    CONST num Z_APPROACH := 300;

    ! Grip heights from the Z=400 mm reference plane
    CONST num H_PAWN   := 133;
    CONST num H_ROOK   := 139;
    CONST num H_KNIGHT := 143;
    CONST num H_BISHOP := 147;
    CONST num H_QUEEN  := 148;
    CONST num H_KING   := 157;

    CONST speeddata vApproach := [100,50,50,50];
    CONST speeddata vDescent := [20,10,10,10];
    CONST speeddata vTransit := [100,100,100,100];

    CONST zonedata zApproach := z50;
    CONST zonedata zFine := fine;

    ! =========================================================
    ! POSITIONS
    ! =========================================================

    ! Bottom-left corner of the board.
    ! Teach this position directly with the robot.
    PERS robtarget pBoardOrigin := [[236,191,300],
        [0,0,1,0],[0,0,0,0],[9E9,9E9,9E9,9E9,9E9,9E9]];

    ! Initial Home position clear of the board.
    ! Teach this position directly with the robot.
    PERS robtarget pHome := [[120,-300,300],
        [0,0,1,0],[0,0,0,0],[9E9,9E9,9E9,9E9,9E9,9E9]];

    ! First storage slot for captured pieces (graveyard).
    PERS robtarget pGraveyard := [[359.59,298.73,300],
        [0,0,1,0],[0,0,0,0],[9E9,9E9,9E9,9E9,9E9,9E9]];

    ! Persistent counter of captured pieces.
    PERS num graveyardCount := 0;

    ! Spacing between pieces in the graveyard.
    CONST num GRAVEYARD_STEP := 50;

    ! =========================================================
    ! TCP VARIABLES
    ! =========================================================

    VAR socketdev server2;
    VAR socketdev client2;

    VAR string message;
    VAR string response;

    VAR string piece;
    VAR string capturedPiece;

    VAR num xOrigin;
    VAR num yOrigin;
    VAR num xDest;
    VAR num yDest;

    VAR bool isCapture;

    VAR num originHeight;
    VAR num destHeight;
    VAR num capturedHeight;

    VAR robtarget pOrigin;
    VAR robtarget pDest;
    VAR robtarget pCurrentGraveyard;

    VAR num x;
    VAR num y;

    ! =========================================================
    ! HELPER FUNCTIONS
    ! =========================================================

    FUNC num PieceHeight(string pieceType)

        IF pieceType = "PAWN" THEN
            RETURN H_PAWN;
        ELSEIF pieceType = "ROOK" THEN
            RETURN H_ROOK;
        ELSEIF pieceType = "KNIGHT" THEN
            RETURN H_KNIGHT;
        ELSEIF pieceType = "BISHOP" THEN
            RETURN H_BISHOP;
        ELSEIF pieceType = "QUEEN" THEN
            RETURN H_QUEEN;
        ELSEIF pieceType = "KING" THEN
            RETURN H_KING;
        ELSE
            RETURN -1;
        ENDIF

    ENDFUNC

    FUNC robtarget SquareTarget(num cx, num cy)

        VAR robtarget p;

        p := pBoardOrigin;

        p.trans.x := pBoardOrigin.trans.x + cx * SQUARE_DIST + 21.5;
        p.trans.y := pBoardOrigin.trans.y - cy * SQUARE_DIST - 21.5;

        RETURN p;

    ENDFUNC

    FUNC robtarget WithHeight(robtarget p, num z)

        p.trans.z := z;

        RETURN p;

    ENDFUNC

    ! =========================================================
    ! PIECE MANIPULATION
    ! =========================================================

    PROC PickPiece(robtarget p, num height)

        VAR robtarget pApproach;
        VAR robtarget pGrip;

        pApproach := WithHeight(p, Z_APPROACH);
        pGrip := WithHeight(p, height);

        MoveJ pApproach, vTransit, zApproach, tool0;
        MoveL pGrip, vDescent, zFine, tool0;

        WaitTime 1;

        ! Activate vacuum gripper (map DO_Vacuum to controller I/O signal)
        SetDO DO_Vacuum, 1;

        WaitTime 1;

        MoveL pApproach, vDescent, zFine, tool0;

    ENDPROC

    PROC PlacePiece(robtarget p, num height)

        VAR robtarget pApproach;
        VAR robtarget pGrip;

        pApproach := WithHeight(p, Z_APPROACH);
        pGrip := WithHeight(p, height);

        MoveJ pApproach, vTransit, zApproach, tool0;
        MoveL pGrip, vDescent, zFine, tool0;

        WaitTime 1;

        ! Deactivate vacuum gripper
        SetDO DO_Vacuum, 0;

        WaitTime 1;

        MoveL pApproach, vDescent, zFine, tool0;

    ENDPROC

    ! =========================================================
    ! PIECE CAPTURE
    ! =========================================================

    PROC CapturePiece(robtarget p, num height)

        VAR robtarget pApproach;
        VAR robtarget pGrip;
        VAR robtarget pDrop;
        VAR robtarget pDropApproach;

        pApproach := WithHeight(p, Z_APPROACH);
        pGrip := WithHeight(p, height);

        ! Pick up the captured piece from the board
        PickPiece p, height;

        ! Compute next graveyard slot position
        pDrop := pGraveyard;

        pDrop.trans.x := pGraveyard.trans.x -
            graveyardCount * GRAVEYARD_STEP;

        pDropApproach := WithHeight(pDrop, Z_APPROACH);

        ! Deposit outside the board
        MoveJ pDropApproach, vTransit, zApproach, tool0;

        MoveL pDrop, vDescent, zFine, tool0;

        WaitTime 1;

        SetDO DO_Vacuum, 0;

        WaitTime 1;

        MoveL pDropApproach, vDescent, zFine, tool0;

        ! Increment captured pieces counter
        graveyardCount := graveyardCount + 1;

    ENDPROC

    ! =========================================================
    ! MOVE EXECUTION
    ! =========================================================

    PROC ExecuteMove()

        originHeight := PieceHeight(piece);
        destHeight := originHeight;

        IF originHeight < 0 THEN
            response := "ERROR: INVALID PIECE";
            RETURN;
        ENDIF

        pOrigin := SquareTarget(xOrigin, yOrigin);
        pDest := SquareTarget(xDest, yDest);

        ! -----------------------------------------------------
        ! If capturing a piece, remove it first
        ! -----------------------------------------------------

        IF isCapture THEN

            capturedHeight := PieceHeight(capturedPiece);

            IF capturedHeight < 0 THEN
                response := "ERROR: INVALID CAPTURED PIECE";
                RETURN;
            ENDIF

            CapturePiece pDest, capturedHeight;

        ENDIF

        ! -----------------------------------------------------
        ! Move own piece
        ! -----------------------------------------------------

        PickPiece pOrigin, originHeight;

        PlacePiece pDest, destHeight;

        ! -----------------------------------------------------
        ! Return to Home and confirm completion
        ! -----------------------------------------------------

        MoveJ pHome, vTransit, zApproach, tool0;

        response := "MOVE COMPLETED";

    ENDPROC

    ! =========================================================
    ! PROCESS MESSAGE
    ! =========================================================

    PROC ProcessMessage()

        VAR num pos;
        VAR num startIdx;
        VAR num fieldIdx;
        VAR num value;
        VAR string token;

        fieldIdx := 0;
        startIdx := 1;

        ! =========================================================
        ! SPLIT MESSAGE BY COMMAS
        ! =========================================================

        FOR pos FROM 1 TO StrLen(message) DO

            IF StrPart(message, pos, 1) = "," THEN

                token := StrPart(message, startIdx, pos-startIdx);

                fieldIdx := fieldIdx + 1;

                IF fieldIdx = 1 THEN

                    ! Field 1: Command
                    IF token <> "MOVE" THEN
                        response := "ERROR: INVALID COMMAND";
                        RETURN;
                    ENDIF

                ELSEIF fieldIdx = 2 THEN

                    ! Field 2: Moving piece
                    piece := token;

                ELSEIF fieldIdx = 3 THEN

                    ! Field 3: Origin X
                    IF StrToVal(token, value) THEN
                        xOrigin := value;
                    ELSE
                        response := "ERROR: INVALID ORIGIN X";
                        RETURN;
                    ENDIF

                ELSEIF fieldIdx = 4 THEN

                    ! Field 4: Origin Y
                    IF StrToVal(token, value) THEN
                        yOrigin := value;
                    ELSE
                        response := "ERROR: INVALID ORIGIN Y";
                        RETURN;
                    ENDIF

                ELSEIF fieldIdx = 5 THEN

                    ! Field 5: Destination X
                    IF StrToVal(token, value) THEN
                        xDest := value;
                    ELSE
                        response := "ERROR: INVALID DEST X";
                        RETURN;
                    ENDIF

                ELSEIF fieldIdx = 6 THEN

                    ! Field 6: Destination Y
                    IF StrToVal(token, value) THEN
                        yDest := value;
                    ELSE
                        response := "ERROR: INVALID DEST Y";
                        RETURN;
                    ENDIF

                ELSEIF fieldIdx = 7 THEN

                    ! Field 7: Capture boolean
                    IF token = "TRUE" THEN

                        isCapture := TRUE;

                    ELSEIF token = "FALSE" THEN

                        isCapture := FALSE;

                    ELSE

                        response := "ERROR: INVALID BOOLEAN";
                        RETURN;

                    ENDIF

                ELSEIF fieldIdx = 8 THEN

                    ! Field 8: Captured piece
                    capturedPiece := token;

                ELSE

                    response := "ERROR: TOO MANY FIELDS";
                    RETURN;

                ENDIF

                startIdx := pos + 1;

            ENDIF

        ENDFOR

        ! =========================================================
        ! PROCESS LAST FIELD WITHOUT TRAILING COMMA
        ! =========================================================

        IF startIdx <= StrLen(message) THEN

            token := StrPart(message, startIdx, StrLen(message)-startIdx+1);

            fieldIdx := fieldIdx + 1;

            IF fieldIdx = 8 THEN

                capturedPiece := token;

            ELSE

                response := "ERROR: INCOMPLETE MESSAGE";
                RETURN;

            ENDIF

        ENDIF

        ! =========================================================
        ! VALIDATE FIELD COUNT
        ! =========================================================

        IF fieldIdx <> 8 THEN

            response := "ERROR: EXPECTED 8 FIELDS";
            RETURN;

        ENDIF

        ! =========================================================
        ! VALIDATE CAPTURE
        ! =========================================================

        IF isCapture = TRUE THEN

            IF capturedPiece = "NONE" THEN

                response := "ERROR: MISSING CAPTURED PIECE";
                RETURN;

            ENDIF

        ELSE

            ! When there is no capture, NONE is required
            IF capturedPiece <> "NONE" THEN

                response := "ERROR: INCOMPATIBLE CAPTURED PIECE";
                RETURN;

            ENDIF

        ENDIF

        ! =========================================================
        ! VALIDATE COORDINATES
        ! =========================================================

        IF xOrigin < 0 OR xOrigin > 7 OR
           yOrigin < 0 OR yOrigin > 7 OR
           xDest < 0 OR xDest > 7 OR
           yDest < 0 OR yDest > 7 THEN

            response := "ERROR: COORDINATES OUT OF BOARD";
            RETURN;

        ENDIF

        ! =========================================================
        ! EXECUTE MOVE
        ! =========================================================

        ExecuteMove;

    ENDPROC

    ! =========================================================
    ! TCP/IP SERVER
    ! =========================================================

    PROC start_server()

        SocketCreate server2;

        SocketBind server2, "0.0.0.0", 5000;

        SocketListen server2;

        WHILE TRUE DO

            SocketAccept server2, client2;

            WHILE TRUE DO

                SocketReceive client2 \Str:=message;

                ProcessMessage;

                SocketSend client2 \Str:=response;

                IF response = "MOVE COMPLETED" THEN
                    EXIT;
                ENDIF

            ENDWHILE

            SocketClose client2;

        ENDWHILE

    ENDPROC

ENDMODULE
