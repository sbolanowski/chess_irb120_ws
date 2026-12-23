MODULE ABB_IRB120_SocketServer

    ! ============================================================
    ! NETWORK CONFIGURATION
    ! ============================================================
    ! IMPORTANT: replace this IP with the REAL ETHERNET IP of the
    ! ABB IRB 120 controller (not the Windows PC IP).
    ! It must belong to the network interface connected to the PC.
    CONST string ROBOT_LOCAL_IP := "192.168.125.1";
    CONST num ROBOT_PORT := 5020;
    CONST num FRAME_BYTES := 80;

    ! ============================================================
    ! HOME POSITION PROVIDED BY THE USER
    ! ============================================================
    PERS robtarget pHome_Gr4 := [[20,-300,300],
        [0,0,1,0],[0,0,0,0],[9E9,9E9,9E9,9E9,9E9,9E9]];

    ! ============================================================
    ! COMMUNICATION VARIABLES
    ! ============================================================
    VAR socketdev serverSocket_Gr4;
    VAR socketdev clientSocket_Gr4;
    VAR string clientAddress;
    VAR string rxFrame;
    VAR string txAck;

    VAR string sX1;
    VAR string sY1;
    VAR string sZ1;
    VAR string sX2;
    VAR string sY2;
    VAR string sZ2;
    VAR num x1;
    VAR num y1;
    VAR num z1;
    VAR num x2;
    VAR num y2;
    VAR num z2;
    VAR num zSafe;
    VAR bool parseOK;
    VAR bool gameRunning := TRUE;

    VAR robtarget pOrigin;
    VAR robtarget pOriginSafe;
    VAR robtarget pDest;
    VAR robtarget pDestSafe;

    ! ============================================================
    ! MAIN PROGRAM
    ! ============================================================
    PROC main_G4()
        TPWrite "ABB IRB 120: TCP server starting";
        MoveJ pHome_Gr4, v100, fine, tool0\WObj:=wobj0;

        SocketCreate serverSocket_Gr4;
        SocketBind serverSocket_Gr4, ROBOT_LOCAL_IP, ROBOT_PORT;
        SocketListen serverSocket_Gr4;
        TPWrite "Waiting for Windows connection...";

        SocketAccept serverSocket_Gr4, clientSocket_Gr4\ClientAddress:=clientAddress;
        TPWrite "Windows connected: " + clientAddress;

        gameRunning := TRUE;
        WHILE gameRunning DO
            ! Python always sends a frame of exactly 80 bytes.
            SocketReceive clientSocket_Gr4\Str:=rxFrame\ReadNoOfBytes:=FRAME_BYTES;
            rxFrame := TrimFrame(rxFrame);

            IF StrPart(rxFrame,1,9) = "END_GAME;" THEN
                txAck := "BYEE";
                SocketSend clientSocket_Gr4\Str:=txAck;
                gameRunning := FALSE;
                TPWrite "End of game received from Windows";
            ELSEIF StrPart(rxFrame,1,5) = "MOVE;" THEN
                parseOK := ParseMove(rxFrame,x1,y1,z1,x2,y2,z2);
                IF parseOK THEN
                    ExecuteMove x1,y1,z1,x2,y2,z2;
                    txAck := "DONE";
                    SocketSend clientSocket_Gr4\Str:=txAck;
                    TPWrite "Move completed. Waiting for next command.";
                ELSE
                    txAck := "FAIL";
                    SocketSend clientSocket_Gr4\Str:=txAck;
                    TPWrite "ERROR: invalid MOVE frame";
                ENDIF
            ELSE
                txAck := "FAIL";
                SocketSend clientSocket_Gr4\Str:=txAck;
                TPWrite "ERROR: unknown command";
            ENDIF
        ENDWHILE

        SocketClose clientSocket_Gr4;
        SocketClose serverSocket_Gr4;
        TPWrite "ABB TCP server closed";
    ENDPROC

    ! ============================================================
    ! FULL MOVE EXECUTION
    ! ============================================================
    PROC ExecuteMove(num ox,num oy,num oz,num dx,num dy,num dz)
        ! Keeps orientation and configuration from pHome_Gr4.
        pOrigin := pHome_Gr4;
        pOrigin.trans := [ox,oy,oz];
        pOriginSafe := pOrigin;
        ! Uses a single safety plane above both working heights
        ! so the XY transit remains strictly horizontal.
        IF oz > dz THEN
            zSafe := oz + 100;
        ELSE
            zSafe := dz + 100;
        ENDIF
        pOriginSafe.trans.z := zSafe;

        pDest := pHome_Gr4;
        pDest.trans := [dx,dy,dz];
        pDestSafe := pDest;
        pDestSafe.trans.z := zSafe;

        ! Ensure vacuum output is off before starting for safety.
        ! Note: map DO_Vacuum to your controller's configured I/O signal.
        SetDO DO_Vacuum,0;

        ! 1. Move above the pick point.
        MoveJ pOriginSafe, v100, z10, tool0\WObj:=wobj0;

        ! 2. Descend vertically to the target height.
        MoveL pOrigin, v50, fine, tool0\WObj:=wobj0;

        ! 3. Grip the piece.
        WaitTime 1.0;
        SetDO DO_Vacuum,1;
        WaitTime 5.0;

        ! 4. Retract vertically in a straight line.
        MoveL pOriginSafe, v80, z5, tool0\WObj:=wobj0;

        ! 5. Horizontal linear transit to destination approach.
        MoveL pDestSafe, v100, z5, tool0\WObj:=wobj0;

        ! 6. Vertical descent to the place point.
        MoveL pDest, v50, fine, tool0\WObj:=wobj0;

        ! 7. Release the piece.
        WaitTime 1.0;
        SetDO DO_Vacuum,0;
        WaitTime 2.0;

        ! 8. Vertical retract and return to Home.
        MoveL pDestSafe, v80, z5, tool0\WObj:=wobj0;
        MoveJ pHome_Gr4, v100, fine, tool0\WObj:=wobj0;
    ENDPROC

    ! ============================================================
    ! MOVE FRAME PARSING
    ! Format: MOVE;x1;y1;z1;x2;y2;z2;
    ! ============================================================
    FUNC bool ParseMove(string frame, VAR num ox, VAR num oy, VAR num oz,
                        VAR num dx, VAR num dy, VAR num dz)
        VAR bool ok1;
        VAR bool ok2;
        VAR bool ok3;
        VAR bool ok4;
        VAR bool ok5;
        VAR bool ok6;

        sX1 := GetField(frame,2);
        sY1 := GetField(frame,3);
        sZ1 := GetField(frame,4);
        sX2 := GetField(frame,5);
        sY2 := GetField(frame,6);
        sZ2 := GetField(frame,7);

        ok1 := StrToVal(sX1,ox);
        ok2 := StrToVal(sY1,oy);
        ok3 := StrToVal(sZ1,oz);
        ok4 := StrToVal(sX2,dx);
        ok5 := StrToVal(sY2,dy);
        ok6 := StrToVal(sZ2,dz);

        RETURN ok1 AND ok2 AND ok3 AND ok4 AND ok5 AND ok6;
    ENDFUNC

    FUNC string GetField(string frame,num fieldNumber)
        VAR num startPos;
        VAR num endPos;
        VAR num currentField;
        VAR num i;

        startPos := 1;
        currentField := 1;
        endPos := 1;

        FOR i FROM 1 TO StrLen(frame) DO
            IF StrPart(frame,i,1) = ";" THEN
                IF currentField = fieldNumber THEN
                    RETURN StrPart(frame,startPos,i-startPos);
                ENDIF
                currentField := currentField + 1;
                startPos := i + 1;
            ENDIF
        ENDFOR
        RETURN "";
    ENDFUNC

    ! Strip trailing padding spaces from the fixed 80-byte frame.
    FUNC string TrimFrame(string frame)
        VAR num lastPos;
        lastPos := StrLen(frame);
        WHILE lastPos > 0 DO
            IF StrPart(frame,lastPos,1) = " " THEN
                lastPos := lastPos - 1;
            ELSE
                RETURN StrPart(frame,1,lastPos);
            ENDIF
        ENDWHILE
        RETURN "";
    ENDFUNC

ENDMODULE
